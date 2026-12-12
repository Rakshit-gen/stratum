mod receipt;
use receipt::Worker;
mod codec;
mod disk;
mod layout;
mod merge;
mod pages;
mod plan;
mod protection;
mod replica;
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
    #[serde(default)]
    stream: bool,
    paged: Option<bool>,
    receipt_id: Option<[u8; 16]>,
    step: Option<u64>,
    world: u32,
    chunk: usize,
    schema: Schema,
    #[serde(default)]
    attempts: BTreeMap<u32, u64>,
    #[serde(default)]
    stripe_width: Option<usize>,
}
#[derive(Serialize, Deserialize, Default)]
struct Catalog {
    epoch: u64,
    active: Option<Session>,
    retained: BTreeSet<u64>,
    #[serde(default)]
    roots: BTreeMap<u64, String>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    paged: BTreeSet<u64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    imports: BTreeMap<String, u64>,
}
#[derive(Serialize, Deserialize)]
struct Manifest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    step: Option<u64>,
    schema: Schema,
    index: Index,
    #[serde(default)]
    pq_v1: Option<protection::Protection>,
}
#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Op {
    Begin {
        paged: Option<bool>,
        step: Option<u64>,
        world: u32,
        chunk: usize,
        schema: Schema,
        stripe_width: Option<usize>,
    },
    Prepare {
        #[serde(flatten)]
        worker: Worker,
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
    Select,
    Restore {
        expected_root: Option<String>,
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
    Audit {
        epoch: u64,
    },
    Repair {
        epoch: u64,
    },
    RepairFrom {
        epoch: u64,
        peer: PathBuf,
    },
    Gc,
    GcPlan,
    Replicate {
        epoch: u64,
        target: PathBuf,
    },
}
#[derive(Deserialize)]
struct Request {
    root: PathBuf,
    #[serde(flatten)]
    op: Op,
}
enum Signal {
    Legacy(extern "C" fn()),
    Checked(extern "C" fn(u8) -> u8),
}
impl Signal {
    fn check(&self, staged: bool) -> Result<()> {
        match self {
            Self::Legacy(f) => {
                if staged {
                    f()
                }
            }
            Self::Checked(f) => ensure!(f(u8::from(staged)) == 1, "source changed during snapshot"),
        }
        Ok(())
    }
}
fn manifest(e: u64) -> String {
    format!("manifest-{e}")
}
impl Catalog {
    // Selection is deliberately explicit. A normal restore must never jump
    // to an older step, and a node-local choice is unsafe for a worker group.
    fn select(&self, p: &Path) -> Result<serde_json::Value> {
        use serde_json::json;
        let mut rejected = Vec::new();
        for &epoch in self.retained.iter().rev() {
            let check = (|| -> Result<_> {
                let root = self
                    .roots
                    .get(&epoch)
                    .context("legacy generation has no catalog digest")?;
                let step = self.verify(p, epoch)?;
                Ok(json!({"epoch":epoch,"step":step,"root":root}))
            })();
            match check {
                Ok(selected) => return Ok(json!({"selected":selected,"rejected":rejected})),
                Err(err) => {
                    if let Some(io) = err.downcast_ref::<std::io::Error>()
                        && io.kind() != std::io::ErrorKind::NotFound
                    {
                        return Err(err);
                    }
                    rejected.push(json!({"epoch":epoch,"reason":format!("{err:#}")}));
                }
            }
        }
        Ok(json!({"selected":null,"rejected":rejected}))
    }
    fn session(&self, e: u64) -> Result<&Session> {
        ensure!(self.epoch == e, "stale worker");
        self.active.as_ref().context("closed epoch")
    }
    fn verify(&self, p: &Path, e: u64) -> Result<Option<u64>> {
        if self.paged.contains(&e) {
            let mut data = Vec::new();
            return self
                .pager(p, e)?
                .scan(|name, hash, len| read_into(&p.join(name), hash, len, &mut data));
        }
        let m = self.open(p, e)?;
        if m.pq_v1.is_some() {
            ensure!(
                protection::audit(p, &m)?.damaged.is_empty(),
                "damaged stripe, inspect audit"
            );
        } else {
            check_payload(p, &m.index, true)?;
        }
        Ok(m.step)
    }
    fn pager(&self, p: &Path, e: u64) -> Result<pages::Pager> {
        ensure!(self.retained.contains(&e), "uncommitted generation");
        let root = self.roots.get(&e).context("missing paged root")?;
        pages::Pager::open(&p.join(manifest(e)), root)
    }
    fn open(&self, p: &Path, e: u64) -> Result<Manifest> {
        ensure!(self.retained.contains(&e), "uncommitted generation");
        let m: Manifest = if self.paged.contains(&e) {
            self.pager(p, e)?.full()?
        } else {
            load_bound(&p.join(manifest(e)), self.roots.get(&e))?
        };
        validate(&m.schema, &m.index)?;
        for b in m.index.values().flat_map(Partition::blocks) {
            object(p, &b.hash)?;
        }
        if let Some(code) = &m.pq_v1 {
            code.validate(&m.index)?;
        }
        Ok(m)
    }
}

fn prepare(p: &Path, worker: Worker, s: &Session, views: Vec<View>, signal: Signal) -> Result<()> {
    ensure!(
        s.attempt(worker.rank)? == worker.attempt,
        "stale rank attempt"
    );
    ensure!(
        s.step == worker.step,
        "training step mismatch for rank {}",
        worker.rank
    );
    let name = worker.name();
    ensure!(!p.join(&name).try_exists()?, "rank already prepared");
    let (tx, rx) = sync_channel::<(String, Vec<u8>)>(1);
    let mut index = Index::new();
    for v in &views {
        v.layout(&s.schema)?;
    }
    fault("before_copy");
    signal.check(false)?;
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
        fault("after_copy");
        signal.check(true)?;
        io.join().map_err(|_| anyhow::anyhow!("writer panic"))??;
        Ok(())
    })?;
    fault("before_receipt");
    worker.publish(p, s, index)
}

fn check_block(p: &Path, b: &Block, scrub: bool, buf: &mut Vec<u8>) -> Result<()> {
    ensure!((1..=MAX).contains(&b.len), "invalid chunk length");
    let file = object(p, &b.hash)?;
    if scrub {
        read_into(&file, &b.hash, b.len, buf).with_context(|| format!("checking {}", b.hash))?;
    } else {
        ensure!(
            fs::metadata(file)?.len() == b.len,
            "missing or truncated chunk"
        );
    }
    Ok(())
}
fn check_payload(p: &Path, index: &Index, scrub: bool) -> Result<()> {
    let mut buf = Vec::new();
    for b in index.values().flat_map(Partition::blocks) {
        check_block(p, b, scrub, &mut buf)?;
    }
    Ok(())
}

fn commit(p: &Path, e: u64, s: Session, scrub: bool) -> Result<(String, bool)> {
    // A coordinator may have died after syncing this unpublished manifest.
    let name = manifest(e);
    if p.join(&name).try_exists()? {
        fs::remove_file(p.join(&name))?;
    }
    if let Some(merged) = merge::Merge::open(p, e, &s)? {
        let root = pages::write_merged(p, &name, e, &s, merged, scrub)?;
        fault("after_manifest");
        return Ok((root, true));
    }
    let mut index = Index::new();
    for rank in 0..s.world {
        let parts = s.worker(e, rank)?.read(p, &s)?;
        for (name, blocks) in parts {
            insert(&mut index, name, blocks)?;
        }
    }
    for blocks in index.values_mut() {
        blocks.sort();
    }
    validate(&s.schema, &index)?;
    let pq_v1 = if let Some(width) = s.stripe_width {
        Some(protection::encode(p, &index, width)?)
    } else {
        check_payload(p, &index, scrub)?;
        None
    };
    // Commit and replication must use the same serializer. Even an omitted
    // optional field changes the digest pinned by the coordinator.
    let paged = s.paged.unwrap_or_else(|| {
        s.schema.len() >= 128 || index.values().flat_map(Partition::blocks).take(256).count() == 256
    });
    let m = Manifest {
        step: s.step,
        schema: s.schema,
        index,
        pq_v1,
    };
    let root = write_manifest(p, &name, &m, paged)?;
    fault("after_manifest");
    Ok((root, paged))
}

fn write_manifest(p: &Path, name: &str, m: &Manifest, paged: bool) -> Result<String> {
    if paged {
        pages::write(p, name, m)
    } else {
        save(p, name, m)
    }
}

fn collect(p: &Path, c: &Catalog, dry: bool) -> Result<(usize, u64)> {
    let mut live = BTreeSet::new();
    for &e in &c.retained {
        live.insert(manifest(e));
        if c.paged.contains(&e) {
            c.pager(p, e)?.scan(|name, _, _| {
                if !live.contains(name) {
                    live.insert(name.to_owned());
                }
                Ok(())
            })?;
            continue;
        }
        let m = c.open(p, e)?;
        if let Some(code) = m.pq_v1 {
            live.extend(code.names());
        }
        live.extend(
            m.index
                .values()
                .flat_map(Partition::blocks)
                .map(|b| b.hash.clone()),
        );
    }
    if let Some(s) = &c.active {
        for rank in 0..s.world {
            let worker = s.worker(c.epoch, rank)?;
            let name = worker.name();
            if p.join(&name).try_exists()? {
                worker.visit(p, s, |b| {
                    live.insert(b.hash.clone());
                    Ok(())
                })?;
                live.insert(name);
            }
        }
    }
    // Persist any catalog rename observed after a previous process died.
    if !dry {
        sync(&File::open(p)?)?;
    }
    fault("marked");
    let mut bytes = 0;
    let mut count = 0;
    for entry in fs::read_dir(p)? {
        let entry = entry?;
        let name = entry.file_name();
        let n = name.to_string_lossy();
        if (n.starts_with(".tmp-")
            || n.starts_with("rank-")
            || n.starts_with("manifest-")
            || protection::is_parity(&n)
            || object(p, &n).is_ok())
            && !live.contains(n.as_ref())
        {
            bytes += entry.metadata()?.len();
            if !dry {
                fs::remove_file(entry.path())?;
            }
            count += 1;
        }
    }
    if !dry {
        sync(&File::open(p)?)?;
    }
    Ok((count, bytes))
}

fn empty_store(p: &Path) -> Result<bool> {
    Ok(fs::read_dir(p)?
        .all(|x| x.is_ok_and(|f| f.file_name().to_string_lossy().starts_with(".tmp-"))))
}

fn run(Request { root, op }: Request, signal: Signal) -> Result<serde_json::Value> {
    use Op::*;
    use serde_json::json;
    let p = root.as_path();
    let dir = File::open(p)?;
    ensure!(dir.metadata()?.is_dir(), "expected dedicated directory");
    if matches!(
        op,
        Prepare { .. }
            | Select
            | Restore { .. }
            | Verify { .. }
            | Inspect { .. }
            | Status
            | Audit { .. }
            | Replicate { .. }
            | Progress { .. }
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
            matches!(op, Begin { .. }) && empty_store(p)?,
            "expected empty store"
        );
        Catalog::default()
    };
    let mut result = json!(null);
    match op {
        Begin {
            paged,
            step,
            world,
            chunk,
            schema,
            stripe_width,
        } => {
            if let Some(width) = stripe_width {
                protection::valid_width(width)?;
            }
            ensure!(
                world > 0 && (16..=MAX as usize).contains(&chunk) && chunk % 16 == 0,
                "invalid world or chunk"
            );
            for t in schema.values() {
                t.bytes()?;
            }
            c.epoch = c.epoch.checked_add(1).context("epoch exhaustion")?;
            c.active = Some(Session {
                stream: true,
                paged,
                step,
                receipt_id: Some(receipt::session_id()?),
                world,
                chunk,
                schema,
                attempts: BTreeMap::new(),
                stripe_width,
            });
            result = json!(c.epoch);
        }
        Progress { epoch, scrub } => {
            let s = c.session(epoch)?;
            let mut prepared = vec![];
            let mut damaged = BTreeMap::new();
            for rank in 0..s.world {
                let worker = s.worker(epoch, rank)?;
                let file = p.join(worker.name());
                if file.try_exists()? {
                    let mut buf = Vec::new();
                    let check = worker.visit(p, s, |b| {
                        if scrub {
                            check_block(p, b, true, &mut buf)?;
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
        Prepare { worker, views } => {
            let session = c.session(worker.epoch)?;
            prepare(p, worker, session, views, signal)?;
            return Ok(result);
        }
        Commit { epoch, scrub } => {
            c.session(epoch)?;
            let session = c.active.take().context("closed epoch")?;
            let (root, paged) = commit(p, epoch, session, scrub)?;
            if paged {
                c.paged.insert(epoch);
            }
            c.roots.insert(epoch, root);
            c.retained.insert(epoch);
        }
        Abort { epoch } => {
            c.session(epoch)?;
            c.active = None;
        }
        Drop { epoch } => {
            ensure!(c.retained.remove(&epoch), "unknown epoch");
            c.roots.remove(&epoch);
            c.paged.remove(&epoch);
            c.imports.retain(|_, e| *e != epoch);
        }
        Replicate { epoch, target } => {
            return Ok(json!(replica::replicate(p, &target, &c, epoch)?));
        }
        Status => return Ok(json!(c)),
        Gc => return Ok(json!(collect(p, &c, false)?.0)),
        GcPlan => {
            let (files, bytes) = collect(p, &c, true)?;
            return Ok(json!({"files":files,"bytes":bytes}));
        }
        Audit { epoch } => return Ok(json!(protection::audit(p, &c.open(p, epoch)?)?)),
        RepairFrom { epoch, peer } => return Ok(json!(replica::repair_from(p, &c, epoch, &peer)?)),
        Repair { epoch } => return Ok(json!(protection::repair(p, &c.open(p, epoch)?)?)),
        Inspect { epoch } if c.paged.contains(&epoch) => {
            return Ok(json!(c.pager(p, epoch)?.schema()?));
        }
        Inspect { epoch } => return Ok(json!(c.open(p, epoch)?.schema)),
        Verify { epoch } => {
            c.verify(p, epoch)?;
            return Ok(result);
        }
        Select => return c.select(p),
        Restore {
            epoch,
            expected_root,
            views,
        } => {
            if let Some(expected) = expected_root {
                ensure!(
                    c.roots.get(&epoch) == Some(&expected),
                    "selected manifest changed"
                );
            }
            fault("reading");
            return Ok(json!(restore::restore(p, &c, epoch, &views)?));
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
pub unsafe extern "C" fn stratum(input: *const c_char, signal: extern "C" fn()) -> *mut c_char {
    unsafe { dispatch(input, Signal::Legacy(signal)) }
}

/// # Safety
/// Same pointer contract as stratum. The callback is called before copying
/// (0) and after the last copy (1). Returning zero prevents publication.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stratum_checked(
    input: *const c_char,
    signal: extern "C" fn(u8) -> u8,
) -> *mut c_char {
    unsafe { dispatch(input, Signal::Checked(signal)) }
}

unsafe fn dispatch(input: *const c_char, signal: Signal) -> *mut c_char {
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

/// Restricted operator interface. Tensor addresses are never parsed from CLI input.
pub fn administer(root: PathBuf, args: &[String]) -> Result<serde_json::Value> {
    use Op::*;
    extern "C" fn noop() {}
    let op = match args {
        [cmd] if cmd == "status" => Status,
        [cmd] if cmd == "select" => Select,
        [cmd] if cmd == "gc-plan" => GcPlan,
        [cmd] if cmd == "gc" => Gc,
        [cmd, e, path] if cmd == "repair-from" => RepairFrom {
            epoch: e.parse()?,
            peer: path.into(),
        },
        [cmd, e, path] if cmd == "replicate" => Replicate {
            epoch: e.parse()?,
            target: path.into(),
        },
        [cmd, e] => {
            let epoch = e.parse()?;
            match cmd.as_str() {
                "audit" => Audit { epoch },
                "verify" => Verify { epoch },
                "repair" => Repair { epoch },
                "inspect" => Inspect { epoch },
                "progress" => Progress { epoch, scrub: true },
                _ => anyhow::bail!("unknown command, see stratum --help"),
            }
        }
        _ => anyhow::bail!("invalid arguments, see stratum --help"),
    };
    run(Request { root, op }, Signal::Legacy(noop))
}
