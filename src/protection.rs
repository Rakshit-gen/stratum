//! Deterministic stripe membership is part of the pq_v1 manifest format.
use crate::{
    Manifest,
    codec::Syndromes,
    disk::*,
    plan::{Index, Partition},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, fs::File, path::Path};

#[derive(Serialize, Deserialize)]
pub struct Protection {
    pub width: usize,
    pub pairs: Vec<[String; 2]>,
}

pub fn valid_width(width: usize) -> Result<()> {
    ensure!((2..=255).contains(&width), "stripe width must be 2..255");
    Ok(())
}

#[derive(Clone)]
struct Member<'a> {
    hash: &'a str,
    len: u64,
    prefix: &'static str,
}
impl Member<'_> {
    fn name(&self) -> String {
        format!("{}{}", self.prefix, self.hash)
    }
    fn available(&self, p: &Path, buf: &mut Vec<u8>) -> Result<bool> {
        let name = self.name();
        read_available(&p.join(&name), self.hash, self.len, buf)
            .with_context(|| format!("reading {name}"))
    }
}

fn unique(index: &Index) -> Vec<Member<'_>> {
    // Stable size grouping limits padding while keeping ties in manifest order.
    let mut seen = BTreeSet::new();
    let mut out: Vec<_> = index
        .values()
        .flat_map(Partition::blocks)
        .filter(|b| seen.insert(&b.hash))
        .map(|b| Member {
            hash: &b.hash,
            len: b.len,
            prefix: "",
        })
        .collect();
    out.sort_by_key(|m| std::cmp::Reverse(m.len));
    out
}

pub(crate) const PREFIXES: [&str; 2] = ["pq1-p-", "pq1-q-"];
pub fn is_parity(name: &str) -> bool {
    PREFIXES.iter().any(|prefix| {
        name.strip_prefix(prefix)
            .is_some_and(|h| h.len() == 64 && h.bytes().all(|x| x.is_ascii_hexdigit()))
    })
}
impl Protection {
    pub fn objects(&self, index: &Index) -> Vec<(String, u64)> {
        let data = unique(index);
        self.names()
            .zip(data.chunks(self.width).flat_map(|c| [c[0].len; 2]))
            .collect()
    }
    pub fn names(&self) -> impl Iterator<Item = String> + '_ {
        self.pairs.iter().flat_map(|pair| {
            PREFIXES
                .into_iter()
                .zip(pair)
                .map(|(prefix, h)| format!("{prefix}{h}"))
        })
    }
    pub fn validate(&self, index: &Index) -> Result<()> {
        valid_width(self.width)?;
        ensure!(
            self.pairs.len() == unique(index).len().div_ceil(self.width)
                && self.names().all(|n| is_parity(&n)),
            "invalid parity metadata"
        );
        Ok(())
    }
}

pub fn encode(p: &Path, index: &Index, width: usize) -> Result<Protection> {
    encode_members(p, &unique(index), width)
}

pub fn encode_ordered(p: &Path, ordered: &[(&str, u64)], width: usize) -> Result<Protection> {
    let members: Vec<_> = ordered
        .iter()
        .map(|&(hash, len)| Member {
            hash,
            len,
            prefix: "",
        })
        .collect();
    encode_members(p, &members, width)
}

fn encode_members(p: &Path, members: &[Member<'_>], width: usize) -> Result<Protection> {
    valid_width(width)?;
    let mut pairs = vec![];
    let mut buf = Vec::new();
    for stripe in members.chunks(width) {
        let mut code = Syndromes::new(stripe.len(), stripe[0].len as usize);
        for (i, m) in stripe.iter().enumerate() {
            ensure!(m.available(p, &mut buf)?, "bad chunk {}", m.hash);
            code.add(i, &buf);
        }
        let hashes = [digest(&code.p), digest(&code.q)];
        for ((prefix, h), bytes) in PREFIXES.into_iter().zip(&hashes).zip([code.p, code.q]) {
            let name = format!("{prefix}{h}");
            let path = p.join(&name);
            if path.try_exists()? {
                read_into(&path, h, bytes.len() as u64, &mut buf)?;
            } else {
                publish(p, &name, &bytes, false)?;
            }
            fault("parity_written");
        }
        pairs.push(hashes);
    }
    sync(&File::open(p)?)?;
    Ok(Protection { width, pairs })
}

// The same ordering drives the compact P/Q format and paged recovery.
pub fn ordered(index: &Index) -> Vec<(&str, u64)> {
    unique(index).into_iter().map(|m| (m.hash, m.len)).collect()
}

#[derive(Serialize, Deserialize)]
pub struct Stripe {
    pub number: usize,
    pub data: Vec<(String, u64)>,
    pub pair: [String; 2],
}
impl Stripe {
    pub fn recover(
        &self,
        p: &Path,
        hash: &str,
        spare: &mut Option<(String, Vec<u8>)>,
    ) -> Result<(Vec<u8>, u64, u64)> {
        let len = self.data.first().context("empty stripe")?.1;
        ensure!(
            self.data.len() <= 255
                && len <= crate::plan::MAX
                && self.data.iter().any(|(h, _)| h == hash),
            "invalid recovery stripe"
        );
        let mut group = vec![];
        for (h, n) in &self.data {
            object(p, h)?;
            ensure!(*n > 0 && *n <= len, "invalid recovery member");
            group.push(Member {
                hash: h,
                len: *n,
                prefix: "",
            });
        }
        for (prefix, h) in PREFIXES.into_iter().zip(&self.pair) {
            object(p, h)?;
            group.push(Member {
                hash: h,
                len,
                prefix,
            });
        }
        recover_group(p, &group, hash, spare)
    }
}

fn stripes(m: &Manifest) -> Vec<Vec<Member<'_>>> {
    let data = unique(&m.index);
    let Some(code) = &m.pq_v1 else {
        return vec![data];
    };
    data.chunks(code.width)
        .zip(&code.pairs)
        .map(|(chunk, pair)| {
            let mut members = chunk.to_vec();
            for (prefix, hash) in PREFIXES.into_iter().zip(pair) {
                members.push(Member {
                    hash,
                    len: chunk[0].len,
                    prefix,
                });
            }
            members
        })
        .collect()
}

#[derive(Serialize)]
pub struct Damage {
    stripe: usize,
    files: Vec<String>,
}
#[derive(Serialize)]
pub struct Audit {
    logical_bytes: u64,
    unique_bytes: u64,
    parity_bytes: u64,
    stripes: usize,
    pub damaged: Vec<Damage>,
    repairable: bool,
}

pub fn audit(p: &Path, m: &Manifest) -> Result<Audit> {
    let groups = stripes(m);
    let mut report = Audit {
        logical_bytes: m
            .index
            .values()
            .flat_map(Partition::blocks)
            .map(|b| b.len)
            .sum(),
        unique_bytes: 0,
        parity_bytes: 0,
        stripes: m.pq_v1.as_ref().map_or(0, |c| c.pairs.len()),
        damaged: vec![],
        repairable: true,
    };
    let mut buf = Vec::new();
    let mut counted = BTreeSet::new();
    for (stripe, group) in groups.iter().enumerate() {
        let mut files = vec![];
        for item in group {
            if item.prefix.is_empty() {
                report.unique_bytes += item.len;
            } else if counted.insert(item.name()) {
                report.parity_bytes += item.len;
            }
            if !item.available(p, &mut buf)? {
                files.push(item.name());
            }
        }
        if !files.is_empty() {
            report.repairable &= m.pq_v1.is_some() && files.len() <= 2;
            report.damaged.push(Damage { stripe, files });
        }
    }
    Ok(report)
}

struct Decoded {
    objects: Vec<(String, Vec<u8>)>,
    reads: u64,
    verified: u64,
}
fn decode(p: &Path, group: &[Member<'_>]) -> Result<Decoded> {
    let mut code = Syndromes::new(group.len() - 2, group[0].len as usize);
    let mut missing = vec![];
    let mut buf = Vec::new();
    let mut out = Decoded {
        objects: vec![],
        reads: 0,
        verified: 0,
    };
    for (i, m) in group.iter().enumerate() {
        if m.available(p, &mut buf)? {
            code.add(i, &buf);
            out.reads += 1;
            out.verified += m.len;
        } else {
            missing.push(i);
            ensure!(
                missing.len() <= 2,
                "unrecoverable stripe: more than two erasures"
            );
        }
    }
    if !missing.is_empty() {
        for (&i, mut data) in missing.iter().zip(code.solve(&missing)?) {
            let m = &group[i];
            data.truncate(m.len as usize);
            ensure!(digest(&data) == m.hash, "reconstruction checksum mismatch");
            out.objects.push((m.name(), data));
        }
    }
    Ok(out)
}

// Degraded reads never publish anything. Their lock is shared with other readers.
pub fn recover(
    p: &Path,
    m: &Manifest,
    hash: &str,
    spare: &mut Option<(String, Vec<u8>)>,
) -> Result<(Vec<u8>, u64, u64)> {
    ensure!(m.pq_v1.is_some(), "bad chunk {hash}, no parity");
    let groups = stripes(m);
    let group = groups
        .iter()
        .find(|g| {
            g.iter()
                .any(|item| item.prefix.is_empty() && item.hash == hash)
        })
        .context("missing stripe")?;
    recover_group(p, group, hash, spare)
}
fn recover_group(
    p: &Path,
    group: &[Member<'_>],
    hash: &str,
    spare: &mut Option<(String, Vec<u8>)>,
) -> Result<(Vec<u8>, u64, u64)> {
    *spare = None;
    let mut out = decode(p, group)?;
    let pos = out
        .objects
        .iter()
        .position(|(name, _)| name == hash)
        .context("inconsistent erasure")?;
    let (_, data) = out.objects.swap_remove(pos);
    *spare = out.objects.pop().filter(|(name, _)| !is_parity(name));
    Ok((data, out.reads, out.verified))
}

pub fn repair(p: &Path, m: &Manifest) -> Result<usize> {
    let report = audit(p, m)?;
    ensure!(report.repairable, "unrecoverable damage, inspect audit");
    let groups = stripes(m);
    let mut count = 0;
    for damage in report.damaged {
        // Other stripes may share an already repaired parity object.
        for (name, data) in decode(p, &groups[damage.stripe])?.objects {
            publish(p, &name, &data, true)?;
            count += 1;
        }
    }
    sync(&File::open(p)?)?;
    Ok(count)
}
