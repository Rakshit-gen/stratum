use crate::{
    Catalog, Manifest,
    disk::*,
    layout::Layout,
    pages::{Leaf, Link, Pager, Parts},
    plan::*,
};
use anyhow::{Result, ensure};
use serde::Serialize;
use std::path::Path;

#[derive(Default, Serialize)]
pub struct Stats {
    useful_bytes: u64,
    verified_bytes: u64,
    reads: u64,
    copies: u64,
    #[serde(skip_serializing_if = "zero")]
    manifest_pages: u64,
    #[serde(skip_serializing_if = "zero")]
    manifest_bytes: u64,
    #[serde(skip_serializing_if = "zero")]
    reconstructed: u64,
}

fn zero(n: &u64) -> bool {
    *n == 0
}

// One verified block survives across short runs, including successive rows of
// a column slice. No list of copy operations is materialized.
struct Reader<'a> {
    dir: &'a Path,
    full: Option<&'a Manifest>,
    hash: String,
    data: Vec<u8>,
    stats: Stats,
    spare: Option<(String, Vec<u8>)>,
}

enum Source<'a> {
    Direct(&'a [Block]),
    Tree(&'a mut Pager, &'a Link),
    Inline(&'a mut Pager, &'a Leaf),
}

impl Reader<'_> {
    // Each intersection advances monotonically through local source bytes.
    // Retain just one block leaf, even for a view spanning the whole tensor.
    fn scatter(
        &mut self,
        mut source: Source<'_>,
        src: &Layout,
        dst: &Layout,
        ptr: usize,
    ) -> Result<()> {
        let mut leaf = Leaf::default();
        src.intersect(dst, |range, offset| {
            let mut cursor = range.start;
            while cursor < range.end {
                let (blocks, stripes, mut backing) = match &mut source {
                    Source::Direct(v) => (*v, &[][..], None),
                    Source::Inline(pager, data) => (
                        data.blocks.as_slice(),
                        data.stripes.as_slice(),
                        Some(&mut **pager),
                    ),
                    Source::Tree(pager, root) => {
                        if leaf.blocks.last().is_none_or(|b| cursor >= b.start + b.len) {
                            leaf = pager.leaf(root, cursor)?;
                        }
                        (
                            leaf.blocks.as_slice(),
                            leaf.stripes.as_slice(),
                            Some(&mut **pager),
                        )
                    }
                };
                let end = blocks
                    .last()
                    .map_or(cursor, |b| range.end.min(b.start + b.len));
                ensure!(end > cursor, "missing block coverage");
                let first = blocks.partition_point(|b| b.start + b.len <= cursor);
                for (i, copy) in plan(blocks, cursor..end).enumerate() {
                    self.copy(
                        &copy,
                        ptr,
                        offset + (cursor - range.start) as usize,
                        dst.bytes,
                        backing.as_deref_mut().zip(stripes.get(first + i).copied()),
                    )?;
                }
                cursor = end;
            }
            Ok(())
        })
    }

    fn copy(
        &mut self,
        copy: &CopyRange<'_>,
        ptr: usize,
        offset: usize,
        bytes: u64,
        recovery: Option<(&mut Pager, usize)>,
    ) -> Result<()> {
        let b = copy.block;
        let p = self.dir;
        if self.hash != b.hash || self.data.len() as u64 != b.len {
            if let Some((_, data)) = self.spare.take_if(|(hash, _)| hash == &b.hash) {
                ensure!(data.len() as u64 == b.len, "reconstruction length");
                self.data = data;
                self.stats.reconstructed += 1;
            } else if read_available(&object(p, &b.hash)?, &b.hash, b.len, &mut self.data)? {
                self.stats.reads += 1;
                self.stats.verified_bytes += b.len;
            } else {
                self.data = Vec::new();
                let (data, reads, verified) = match (recovery, self.full) {
                    (Some((pager, number)), _) => {
                        pager.stripe(number)?.recover(p, &b.hash, &mut self.spare)?
                    }
                    (_, Some(m)) => crate::protection::recover(p, m, &b.hash, &mut self.spare)?,
                    _ => anyhow::bail!("bad chunk {}, no parity", b.hash),
                };
                ensure!(data.len() as u64 == b.len, "reconstruction length");
                self.data = data;
                self.stats.reads += reads;
                self.stats.verified_bytes += verified;
                self.stats.reconstructed += 1;
            }
            self.hash.clone_from(&b.hash);
        }
        let data = &self.data[copy.src.clone()];
        let pos = offset + copy.dst;
        ensure!(
            pos.checked_add(data.len())
                .is_some_and(|end| end <= bytes as usize),
            "invalid destination"
        );
        // The ABI guarantees exclusive storage. All offsets are relative
        // to the contiguous local tensor, never to a global allocation.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), (ptr + pos) as *mut u8, data.len());
        }
        self.stats.copies += 1;
        self.stats.useful_bytes += data.len() as u64;
        Ok(())
    }

    fn rectangle(
        &mut self,
        v: &View,
        dst: &Layout,
        spec: &Spec,
        origin: &[u64],
        shape: &[u64],
        blocks: Source<'_>,
    ) -> Result<()> {
        let src = Layout::tile(spec, origin, shape)?;
        if let (Some(o), Some(s)) = (&v.origin, &v.shape)
            && (0..o.len()).any(|i| o[i] + s[i] <= origin[i] || origin[i] + shape[i] <= o[i])
        {
            return Ok(());
        }
        self.scatter(blocks, &src, dst, v.ptr)
    }
}

pub fn restore(p: &Path, catalog: &Catalog, epoch: u64, views: &[View]) -> Result<Stats> {
    let mut full = None;
    let mut paged = if catalog.paged.contains(&epoch) {
        let mut pager = catalog.pager(p, epoch)?;
        let (schema, parts) = pager.headers(views)?;
        Some((pager, schema, parts))
    } else {
        full = Some(catalog.open(p, epoch)?);
        None
    };
    let schema = match &paged {
        Some((_, s, _)) => s,
        None => &full.as_ref().unwrap().schema,
    };
    let layouts = views
        .iter()
        .map(|v| v.layout(schema))
        .collect::<Result<Vec<_>>>()?;
    let mut spans: Vec<_> = views
        .iter()
        .filter(|v| v.size != 0)
        .map(|v| (v.ptr, v.ptr + v.size))
        .collect();
    spans.sort_unstable();
    ensure!(
        spans.windows(2).all(|w| w[0].1 <= w[1].0),
        "aliased restore destinations"
    );
    let mut reader = Reader {
        dir: p,
        full: full.as_ref(),
        hash: String::new(),
        data: vec![],
        stats: Stats::default(),
        spare: None,
    };
    for (v, dst) in views.iter().zip(layouts) {
        if dst.bytes == 0 {
            continue;
        }
        let before = reader.stats.useful_bytes;
        if let Some((pager, schema, parts)) = &mut paged {
            let spec = &schema[&v.name];
            match &parts[&v.name] {
                Parts::Inline(data) => reader.scatter(
                    Source::Inline(pager, data),
                    &Layout::flat(0..spec.bytes()?),
                    &dst,
                    v.ptr,
                )?,
                Parts::Flat(link) => reader.scatter(
                    Source::Tree(pager, link),
                    &Layout::flat(0..spec.bytes()?),
                    &dst,
                    v.ptr,
                )?,
                Parts::Packed(tiles) => {
                    for t in tiles {
                        reader.rectangle(
                            v,
                            &dst,
                            spec,
                            &t.origin,
                            &t.shape,
                            Source::Tree(pager, &t.blocks),
                        )?;
                    }
                }
                Parts::Empty => anyhow::bail!("missing blocks for nonempty tensor"),
            }
        } else {
            let m = full.as_ref().unwrap();
            let spec = &m.schema[&v.name];
            match &m.index[&v.name] {
                Partition::Flat(blocks) => reader.scatter(
                    Source::Direct(blocks),
                    &Layout::flat(0..spec.bytes()?),
                    &dst,
                    v.ptr,
                )?,
                Partition::Packed { tiles } => {
                    for t in tiles {
                        reader.rectangle(
                            v,
                            &dst,
                            spec,
                            &t.origin,
                            &t.shape,
                            Source::Direct(&t.blocks),
                        )?;
                    }
                }
            }
        }
        ensure!(
            reader.stats.useful_bytes - before == dst.bytes,
            "incomplete scatter"
        );
    }
    if let Some((pager, _, _)) = paged {
        reader.stats.manifest_pages = pager.pages;
        reader.stats.manifest_bytes = pager.bytes;
    }
    Ok(reader.stats)
}
