//! Copy a committed generation between two stores, without sharing inodes.
use crate::{Catalog, Manifest, disk::*, manifest, plan::Partition};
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
    m: &Manifest,
    paged: bool,
    root: Option<&String>,
) -> Result<Transfer> {
    let dir = File::open(target)?;
    ensure!(dir.metadata()?.is_dir(), "expected destination directory");
    ensure!(
        source.canonicalize()? != target.canonicalize()?,
        "same store"
    );
    dir.try_lock().context("destination busy, retry later")?;
    let catalog = target.join("catalog");
    let mut c: Catalog = if catalog.try_exists()? {
        load(&catalog)?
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
    let id = if paged {
        root.context("missing paged identity")?.clone()
    } else {
        fingerprint(m)?
    };
    let existing = c.imports.get(&id).copied();
    let epoch = if let Some(e) = existing {
        let stored = c.open(target, e)?;
        if paged {
            ensure!(
                c.paged.contains(&e) && c.roots.get(&e) == Some(&id),
                "replica manifest mismatch"
            );
        } else {
            ensure!(fingerprint(&stored)? == id, "replica manifest mismatch");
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
    let mut files = BTreeMap::new();
    for b in m.index.values().flat_map(Partition::blocks) {
        files.insert(b.hash.clone(), b.len);
    }
    if let Some(code) = &m.pq_v1 {
        for (name, len) in code.objects(&m.index) {
            files.insert(name, len);
        }
    }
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
        let name = manifest(epoch);
        if target.join(&name).try_exists()? {
            fs::remove_file(target.join(&name))?;
        }
        let root = crate::write_manifest(target, &name, m, paged)?;
        ensure!(root == id, "replica serialization mismatch");
        if paged {
            c.paged.insert(epoch);
        }
        c.roots.insert(epoch, root);
        fault("replica_ready");
        c.epoch = epoch;
        c.retained.insert(epoch);
        c.imports.insert(id, epoch);
        save(target, "catalog", &c)?;
        fault("replica_committed");
    }
    Ok(transfer)
}
