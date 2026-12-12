//! Copy a committed generation between two stores, without sharing inodes.
use crate::{Catalog, Manifest, disk::*, manifest, pages::Pager, plan::Partition};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{
    collections::BTreeMap,
    fs::{self, File},
    path::Path,
};

#[derive(Serialize)]
pub struct Transfer {
    epoch: u64,
    copied_bytes: u64,
    reused_bytes: u64,
    already_committed: bool,
}

fn fingerprint(m: &Manifest) -> Result<String> {
    Ok(digest(&serde_json::to_vec(m)?))
}

pub fn replicate(
    source: &Path,
    target: &Path,
    catalog: &Catalog,
    src_epoch: u64,
) -> Result<Transfer> {
    ensure!(
        catalog.retained.contains(&src_epoch),
        "uncommitted generation"
    );
    let (legacy, id) = if catalog.paged.contains(&src_epoch) {
        (
            None,
            catalog
                .roots
                .get(&src_epoch)
                .context("missing paged identity")?
                .clone(),
        )
    } else {
        let m = catalog.open(source, src_epoch)?;
        let id = fingerprint(&m)?;
        (Some(m), id)
    };
    let dir = File::open(target)?;
    ensure!(dir.metadata()?.is_dir(), "expected destination directory");
    ensure!(
        source.canonicalize()? != target.canonicalize()?,
        "same store"
    );
    dir.try_lock().context("destination busy, retry later")?;
    let dest_catalog = target.join("catalog");
    let mut c: Catalog = if dest_catalog.try_exists()? {
        load(&dest_catalog)?
    } else {
        ensure!(
            crate::empty_store(target)?,
            "destination is not an empty store"
        );
        let empty = Catalog::default();
        save(target, "catalog", &empty)?;
        empty
    };
    ensure!(c.active.is_none(), "destination has active workers");
    let existing = c.imports.get(&id).copied();
    let epoch = if let Some(e) = existing {
        if legacy.is_some() {
            ensure!(
                fingerprint(&c.open(target, e)?)? == id,
                "replica manifest mismatch"
            );
        } else {
            ensure!(
                c.paged.contains(&e) && c.roots.get(&e) == Some(&id) && c.retained.contains(&e),
                "replica manifest mismatch"
            );
            // A retry must detect a damaged source even when the target already exists.
            catalog.pager(source, src_epoch)?.scan(|_, _, _| Ok(()))?;
        }
        e
    } else {
        c.epoch.checked_add(1).context("epoch exhaustion")?
    };
    let mut transfer = Transfer {
        epoch,
        copied_bytes: 0,
        reused_bytes: 0,
        already_committed: existing.is_some(),
    };

    let name = manifest(epoch);
    let dest_manifest = target.join(&name);
    if existing.is_none() && dest_manifest.try_exists()? {
        fs::remove_file(&dest_manifest)?;
    }
    if legacy.is_none() && existing.is_none() {
        // The catalog is the visibility boundary. Until it advances a
        // complete or torn manifest here is an orphan, safe for GC.
        let mut input = File::open(source.join(manifest(src_epoch)))?;
        let mut out = File::create_new(&dest_manifest)?;
        std::io::copy(&mut input, &mut out)?;
        sync(&out)?;
        fault("replica_pages");
    }
    let files = inventory(legacy.as_ref(), &dest_manifest, &id)?;
    let mut buf = Vec::new();
    for (name, len) in files {
        let hash = &name[name.len() - 64..];
        let dest = target.join(&name);
        if dest.try_exists()? {
            read_into(&dest, hash, len, &mut buf)?;
            transfer.reused_bytes += len;
        } else {
            read_into(&source.join(&name), hash, len, &mut buf)?;
            publish(target, &name, &buf, false)?;
            transfer.copied_bytes += len;
            fault("replica_object");
        }
    }
    sync(&dir)?;
    if existing.is_none() {
        if let Some(m) = legacy {
            let root = crate::write_manifest(target, &name, &m, false)?;
            ensure!(root == id, "replica serialization mismatch");
        } else {
            c.paged.insert(epoch);
        }
        c.roots.insert(epoch, id.clone());
        fault("replica_ready");
        c.epoch = epoch;
        c.retained.insert(epoch);
        c.imports.insert(id, epoch);
        save(target, "catalog", &c)?;
        fault("replica_committed");
    }
    Ok(transfer)
}

fn inventory(legacy: Option<&Manifest>, path: &Path, id: &str) -> Result<BTreeMap<String, u64>> {
    let mut files = BTreeMap::new();
    if let Some(m) = legacy {
        for b in m.index.values().flat_map(Partition::blocks) {
            files.insert(b.hash.clone(), b.len);
        }
        if let Some(code) = &m.pq_v1 {
            files.extend(code.objects(&m.index));
        }
    } else {
        Pager::open(path, id)?.scan(|name, _, len| {
            if let Some(old) = files.get(name) {
                ensure!(*old == len, "inconsistent replica object length");
            } else {
                files.insert(name.to_owned(), len);
            }
            Ok(())
        })?;
    }
    Ok(files)
}

#[derive(Serialize)]
pub struct Repair {
    peer_epoch: u64,
    repaired_objects: u64,
    repaired_bytes: u64,
    replaced_manifest: bool,
}

// Compare complete files, including the unauthenticated SPG1 trailer.
// The peer inventory is independently authenticated against the local root.
fn file_hash(path: &Path) -> Result<blake3::Hash> {
    let mut h = blake3::Hasher::new();
    h.update_reader(File::open(path)?)?;
    Ok(h.finalize())
}

pub fn repair_from(local: &Path, c: &Catalog, epoch: u64, peer: &Path) -> Result<Repair> {
    ensure!(c.retained.contains(&epoch), "uncommitted generation");
    let id = c.roots.get(&epoch).context("no pinned manifest digest")?;
    let paged = c.paged.contains(&epoch);
    ensure!(local.canonicalize()? != peer.canonicalize()?, "same store");
    let lock = File::open(peer)?;
    lock.try_lock_shared().context("peer busy, retry later")?;
    let donor: Catalog = load(&peer.join("catalog"))?;
    let &peer_epoch = donor
        .retained
        .iter()
        .rev()
        .find(|e| donor.roots.get(e) == Some(id) && donor.paged.contains(e) == paged)
        .context("peer has no matching retained root")?;
    let src = peer.join(manifest(peer_epoch));
    let dst = local.join(manifest(epoch));
    let legacy = if paged {
        None
    } else {
        Some(donor.open(peer, peer_epoch)?)
    };
    let files = inventory(legacy.as_ref(), &src, id)?;
    let mut report = Repair {
        peer_epoch,
        repaired_objects: 0,
        repaired_bytes: 0,
        replaced_manifest: false,
    };
    let mut buf = Vec::new();
    for (name, len) in files {
        let hash = &name[name.len() - 64..];
        if read_available(&local.join(&name), hash, len, &mut buf)? {
            continue;
        }
        read_into(&peer.join(&name), hash, len, &mut buf)
            .with_context(|| format!("bad peer object {name}"))?;
        publish(local, &name, &buf, true)?;
        report.repaired_objects += 1;
        report.repaired_bytes += len;
        fault("peer_object");
    }
    let dir = File::open(local)?;
    sync(&dir)?;
    if !dst.try_exists()? || file_hash(&dst)? != file_hash(&src)? {
        let (tmp, mut out) = temporary(local)?;
        std::io::copy(&mut File::open(&src)?, &mut out)?;
        sync(&out)?;
        if paged {
            Pager::open(&tmp, id)?.scan(|_, _, _| Ok(()))?;
        } else {
            load_bound::<Manifest>(&tmp, Some(id))?;
        }
        fault("peer_manifest_ready");
        fs::rename(tmp, dst)?;
        fault("peer_manifest_installed");
        sync(&dir)?;
        report.replaced_manifest = true;
    }
    c.verify(local, epoch)?;
    Ok(report)
}
