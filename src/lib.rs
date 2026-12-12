mod disk;
mod plan;
use anyhow::{Context, Result, ensure};
use disk::*;
use plan::*;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    ffi::{CStr, CString, c_char},
    fs::{self, File},
    path::{Path, PathBuf},
    sync::mpsc::sync_channel,
};

#[derive(Serialize, Deserialize)]
struct Session {
    world: u32,
    chunk: usize,
    schema: Schema,
}
#[derive(Serialize, Deserialize, Default)]
struct Catalog {
    epoch: u64,
    active: Option<Session>,
    retained: BTreeSet<u64>,
}
#[derive(Serialize, Deserialize)]
struct Manifest {
    schema: Schema,
    index: Index,
}
#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Op {
    Begin {
        world: u32,
        chunk: usize,
        schema: Schema,
    },
    Prepare {
        epoch: u64,
        rank: u32,
        views: Vec<View>,
    },
    Commit {
        epoch: u64,
    },
    Abort {
        epoch: u64,
    },
    Drop {
        epoch: u64,
    },
    Restore {
        epoch: u64,
        views: Vec<View>,
    },
    Verify {
        epoch: u64,
    },
    Inspect {
        epoch: u64,
    },
    Status,
    Gc,
}
#[derive(Deserialize)]
struct Request {
    root: PathBuf,
    #[serde(flatten)]
    op: Op,
}
type Signal = extern "C" fn();
fn receipt(e: u64, r: u32) -> String {
    format!("rank-{e}-{r}")
}
fn manifest(e: u64) -> String {
    format!("manifest-{e}")
}
impl Catalog {
    fn session(&self, e: u64) -> Result<&Session> {
        ensure!(self.epoch == e, "stale worker");
        self.active.as_ref().context("closed epoch")
    }
    fn open(&self, p: &Path, e: u64) -> Result<Manifest> {
        ensure!(self.retained.contains(&e), "uncommitted generation");
        let m: Manifest = load(&p.join(manifest(e)))?;
        validate(&m.schema, &m.index)?;
        Ok(m)
    }
}

fn prepare(p: &Path, e: u64, r: u32, s: &Session, views: Vec<View>, signal: Signal) -> Result<()> {
    ensure!(r < s.world, "invalid rank");
    let name = receipt(e, r);
    ensure!(!p.join(&name).try_exists()?, "rank already prepared");
    let (tx, rx) = sync_channel::<(String, Vec<u8>)>(1);
    let mut index = Index::new();
    let views = views
        .into_iter()
        .map(|v| Ok((v.range(&s.schema)?, v)))
        .collect::<Result<Vec<_>>>()?;
    std::thread::scope(|scope| -> Result<()> {
        let io = scope.spawn(move || -> Result<()> {
            for (hash, data) in rx {
                let path = object(p, &hash)?;
                if path.try_exists()? {
                    read_checked(&path, &hash, data.len() as u64)?;
                } else {
                    publish(p, &hash, &data, false)?;
                }
            }
            sync(&File::open(p)?)?;
            Ok(())
        });
        for (range, v) in views {
            let blocks = index.entry(v.name).or_default();
            for offset in (0..v.size).step_by(s.chunk) {
                let len = s.chunk.min(v.size - offset);
                // No borrow of Python storage survives the copy or staging signal.
                let data =
                    unsafe { std::slice::from_raw_parts((v.ptr + offset) as *const u8, len) }
                        .to_vec();
                let hash = digest(&data);
                blocks.push(Block {
                    start: range.start + offset as u64,
                    len: len as u64,
                    hash: hash.clone(),
                });
                if tx.send((hash, data)).is_err() {
                    io.join().map_err(|_| anyhow::anyhow!("writer panic"))??;
                    anyhow::bail!("writer disconnected");
                }
            }
        }
        drop(tx);
        signal();
        io.join().map_err(|_| anyhow::anyhow!("writer panic"))??;
        Ok(())
    })?;
    fault("before_receipt");
    save(p, &name, &index)
}

fn commit(p: &Path, e: u64, s: &Session) -> Result<()> {
    let mut index = Index::new();
    for rank in 0..s.world {
        let parts: Index = load(&p.join(receipt(e, rank)))?;
        for (name, blocks) in parts {
            index.entry(name).or_default().extend(blocks);
        }
    }
    for blocks in index.values_mut() {
        blocks.sort_unstable_by_key(|b| b.start);
    }
    validate(&s.schema, &index)?;
    for b in index.values().flatten() {
        ensure!(
            fs::metadata(object(p, &b.hash)?)?.len() == b.len,
            "missing or truncated chunk"
        );
    }
    // A coordinator may have died after syncing this unpublished manifest.
    let name = manifest(e);
    if p.join(&name).try_exists()? {
        fs::remove_file(p.join(&name))?;
    }
    #[derive(Serialize)]
    struct Pending<'a> {
        schema: &'a Schema,
        index: Index,
    }
    save(
        p,
        &name,
        &Pending {
            schema: &s.schema,
            index,
        },
    )?;
    fault("after_manifest");
    Ok(())
}

fn collect(p: &Path, c: &Catalog) -> Result<usize> {
    let mut live = BTreeSet::new();
    for &e in &c.retained {
        let m = c.open(p, e)?;
        live.insert(manifest(e));
        live.extend(m.index.into_values().flatten().map(|b| b.hash));
    }
    if let Some(s) = &c.active {
        for rank in 0..s.world {
            let name = receipt(c.epoch, rank);
            if p.join(&name).try_exists()? {
                let parts: Index = load(&p.join(&name))?;
                live.insert(name);
                live.extend(parts.into_values().flatten().map(|b| b.hash));
            }
        }
    }
    // Persist any catalog rename observed after a previous process died.
    sync(&File::open(p)?)?;
    fault("marked");
    let mut count = 0;
    for entry in fs::read_dir(p)? {
        let entry = entry?;
        let name = entry.file_name();
        let n = name.to_string_lossy();
        if (n.starts_with(".tmp-")
            || n.starts_with("rank-")
            || n.starts_with("manifest-")
            || object(p, &n).is_ok())
            && !live.contains(n.as_ref())
        {
            fs::remove_file(entry.path())?;
            count += 1;
        }
    }
    sync(&File::open(p)?)?;
    Ok(count)
}

fn run(Request { root, op }: Request, signal: Signal) -> Result<serde_json::Value> {
    use Op::*;
    use serde_json::json;
    let p = root.as_path();
    let dir = File::open(p)?;
    ensure!(dir.metadata()?.is_dir(), "expected dedicated directory");
    if matches!(
        op,
        Prepare { .. } | Restore { .. } | Verify { .. } | Inspect { .. } | Status
    ) {
        dir.lock_shared()?
    } else {
        dir.lock()?
    }
    let path = p.join("catalog");
    let mut c: Catalog = if path.try_exists()? {
        load(&path)?
    } else {
        ensure!(
            matches!(op, Begin { .. })
                && fs::read_dir(p)?
                    .all(|x| x.is_ok_and(|f| f.file_name().to_string_lossy().starts_with(".tmp-"))),
            "expected empty store"
        );
        Catalog::default()
    };
    let mut result = json!(null);
    match op {
        Begin {
            world,
            chunk,
            schema,
        } => {
            ensure!(
                world > 0 && (16..=MAX as usize).contains(&chunk) && chunk % 16 == 0,
                "invalid world or chunk"
            );
            for t in schema.values() {
                t.bytes()?;
            }
            c.epoch = c.epoch.checked_add(1).context("epoch exhaustion")?;
            c.active = Some(Session {
                world,
                chunk,
                schema,
            });
            result = json!(c.epoch);
        }
        Prepare { epoch, rank, views } => {
            prepare(p, epoch, rank, c.session(epoch)?, views, signal)?;
            return Ok(result);
        }
        Commit { epoch } => {
            commit(p, epoch, c.session(epoch)?)?;
            c.retained.insert(epoch);
            c.active = None;
        }
        Abort { epoch } => {
            c.session(epoch)?;
            c.active = None;
        }
        Drop { epoch } => ensure!(c.retained.remove(&epoch), "unknown epoch"),
        Status => return Ok(json!(c)),
        Gc => return Ok(json!(collect(p, &c)?)),
        Inspect { epoch } => return Ok(json!(c.open(p, epoch)?.schema)),
        Verify { epoch } => {
            for b in c.open(p, epoch)?.index.values().flatten() {
                read_checked(&object(p, &b.hash)?, &b.hash, b.len)?;
            }
            return Ok(result);
        }
        Restore { epoch, views } => {
            let m = c.open(p, epoch)?;
            fault("reading");
            for v in views {
                let range = v.range(&m.schema)?;
                let blocks = m.index.get(&v.name).map(Vec::as_slice).unwrap_or_default();
                for copy in plan(blocks, range) {
                    let b = copy.block;
                    let data = read_checked(&object(p, &b.hash)?, &b.hash, b.len)?;
                    let src = &data[copy.src];
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src.as_ptr(),
                            (v.ptr + copy.dst) as *mut u8,
                            src.len(),
                        );
                    }
                }
            }
            return Ok(result);
        }
    }
    save(p, "catalog", &c)?;
    Ok(result)
}

/// # Safety
/// Trusted local ABI. Input must be a live C string. Each view addresses valid
/// immutable bytes until signal or exclusive writable bytes through restore.
/// The signal callback must remain valid until return and must not reenter.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stratum(input: *const c_char, signal: Signal) -> *mut c_char {
    let response = std::panic::catch_unwind(|| -> Result<_> {
        let req = serde_json::from_slice(unsafe { CStr::from_ptr(input) }.to_bytes())?;
        run(req, signal)
    });
    let value = match response {
        Ok(Ok(v)) => serde_json::json!({"value":v}),
        Ok(Err(e)) => serde_json::json!({"error":format!("{e:#}")}),
        Err(_) => serde_json::json!({"error":"internal panic"}),
    };
    CString::new(value.to_string()).unwrap().into_raw()
}
/// # Safety
/// Pass the result of stratum exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn release(p: *mut c_char) {
    drop(unsafe { CString::from_raw(p) })
}
