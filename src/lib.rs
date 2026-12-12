mod disk;
mod layout;
mod plan;
mod restore;
use anyhow::{Context, Result, ensure};
use disk::*;
use plan::*;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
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
    #[serde(default)]
    attempts: BTreeMap<u32, u64>,
}
impl Session {
    fn attempt(&self, rank: u32) -> Result<u64> {
        ensure!(rank < self.world, "invalid rank");
        Ok(self.attempts.get(&rank).copied().unwrap_or(0))
    }
    fn receipt(&self, e: u64, r: u32) -> Result<String> {
        let attempt = self.attempt(r)?;
        Ok(if attempt == 0 {
            format!("rank-{e}-{r}")
        } else {
            format!("rank-{e}-{r}-{attempt}")
        })
    }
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
        #[serde(default)]
        attempt: u64,
        views: Vec<View>,
    },
    Replace {
        epoch: u64,
        rank: u32,
        expected: u64,
    },
    Progress {
        epoch: u64,
        #[serde(default)]
        scrub: bool,
    },
    Commit {
        epoch: u64,
        #[serde(default)]
        scrub: bool,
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

fn prepare(
    p: &Path,
    e: u64,
    r: u32,
    attempt: u64,
    s: &Session,
    views: Vec<View>,
    signal: Signal,
) -> Result<()> {
    ensure!(s.attempt(r)? == attempt, "stale rank attempt");
    let name = s.receipt(e, r)?;
    ensure!(!p.join(&name).try_exists()?, "rank already prepared");
    let (tx, rx) = sync_channel::<(String, Vec<u8>)>(1);
    let mut index = Index::new();
    for v in &views {
        v.layout(&s.schema)?;
    }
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
        for v in views {
            if v.size == 0 {
                continue;
            }
            let mut blocks = Vec::new();
            let base = v.start * s.schema[&v.name].width()?;

            for offset in (0..v.size).step_by(s.chunk) {
                let len = s.chunk.min(v.size - offset);
                // No borrow of Python storage survives the copy or staging signal.
                let data =
                    unsafe { std::slice::from_raw_parts((v.ptr + offset) as *const u8, len) }
                        .to_vec();
                let hash = digest(&data);
                blocks.push(Block {
                    start: base + offset as u64,
                    len: len as u64,
                    hash: hash.clone(),
                });
                if tx.send((hash, data)).is_err() {
                    io.join().map_err(|_| anyhow::anyhow!("writer panic"))??;
                    anyhow::bail!("writer disconnected");
                }
            }
            let part = match (v.origin, v.shape) {
                (Some(origin), Some(shape)) => Partition::Packed {
                    tiles: vec![Tile {
                        origin,
                        shape,
                        blocks,
                    }],
                },
                _ => Partition::Flat(blocks),
            };
            insert(&mut index, v.name, part)?;
        }
        drop(tx);
        signal();
        io.join().map_err(|_| anyhow::anyhow!("writer panic"))??;
        Ok(())
    })?;
    fault("before_receipt");
    save(p, &name, &index)
}

fn check_payload(p: &Path, index: &Index, scrub: bool) -> Result<()> {
    let mut buf = Vec::new();
    for b in index.values().flat_map(Partition::blocks) {
        ensure!((1..=MAX).contains(&b.len), "invalid chunk length");
        let file = object(p, &b.hash)?;
        if scrub {
            read_into(&file, &b.hash, b.len, &mut buf)
                .with_context(|| format!("checking {}", b.hash))?;
        } else {
            ensure!(
                fs::metadata(file)?.len() == b.len,
                "missing or truncated chunk"
            );
        }
    }
    Ok(())
}

fn commit(p: &Path, e: u64, s: &Session, scrub: bool) -> Result<()> {
    let mut index = Index::new();
    for rank in 0..s.world {
        let parts: Index = load(&p.join(s.receipt(e, rank)?))?;
        for (name, blocks) in parts {
            insert(&mut index, name, blocks)?;
        }
    }
    for blocks in index.values_mut() {
        blocks.sort();
    }
    validate(&s.schema, &index)?;
    check_payload(p, &index, scrub)?;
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
        live.extend(
            m.index
                .values()
                .flat_map(Partition::blocks)
                .map(|b| b.hash.clone()),
        );
    }
    if let Some(s) = &c.active {
        for rank in 0..s.world {
            let name = s.receipt(c.epoch, rank)?;
            if p.join(&name).try_exists()? {
                let parts: Index = load(&p.join(&name))?;
                live.insert(name);
                live.extend(
                    parts
                        .values()
                        .flat_map(Partition::blocks)
                        .map(|b| b.hash.clone()),
                );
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
        Prepare { .. } | Restore { .. } | Verify { .. } | Inspect { .. } | Status | Progress { .. }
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
                attempts: BTreeMap::new(),
            });
            result = json!(c.epoch);
        }
        Progress { epoch, scrub } => {
            let s = c.session(epoch)?;
            let mut prepared = vec![];
            let mut damaged = BTreeMap::new();
            for rank in 0..s.world {
                let file = p.join(s.receipt(epoch, rank)?);
                if file.try_exists()? {
                    let check = load::<Index>(&file).and_then(|parts| {
                        if scrub {
                            check_payload(p, &parts, true)?;
                        }
                        Ok(())
                    });
                    match check {
                        Ok(()) => prepared.push(rank),
                        Err(err) => {
                            damaged.insert(rank, format!("{err:#}"));
                        }
                    }
                }
            }
            return Ok(
                json!({"world":s.world,"prepared":prepared,"attempts":s.attempts,"damaged":damaged}),
            );
        }
        Replace {
            epoch,
            rank,
            expected,
        } => {
            ensure!(
                c.session(epoch)?.attempt(rank)? == expected,
                "stale rank attempt"
            );
            let next = expected.checked_add(1).context("attempt exhaustion")?;
            c.active
                .as_mut()
                .context("closed epoch")?
                .attempts
                .insert(rank, next);
            result = json!(next);
        }
        Prepare {
            epoch,
            rank,
            attempt,
            views,
        } => {
            prepare(p, epoch, rank, attempt, c.session(epoch)?, views, signal)?;
            return Ok(result);
        }
        Commit { epoch, scrub } => {
            commit(p, epoch, c.session(epoch)?, scrub)?;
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
            check_payload(p, &c.open(p, epoch)?.index, true)?;
            return Ok(result);
        }
        Restore { epoch, views } => {
            let m = c.open(p, epoch)?;
            fault("reading");
            return Ok(json!(restore::restore(p, &m, &views)?));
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
