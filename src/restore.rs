use crate::{Manifest, disk::*, layout::Layout, plan::*};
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
    reconstructed: u64,
}

fn zero(n: &u64) -> bool {
    *n == 0
}

// One verified block survives across short runs, including successive rows of
// a column slice. No list of copy operations is materialized.
struct Reader<'a> {
    manifest: &'a Manifest,
    hash: String,
    data: Vec<u8>,
    stats: Stats,
    spare: Option<(String, Vec<u8>)>,
}

impl Reader<'_> {
    fn scatter(
        &mut self,
        p: &Path,
        blocks: &[Block],
        src: &Layout,
        dst: &Layout,
        ptr: usize,
    ) -> Result<()> {
        src.intersect(dst, |range, offset| {
            for copy in plan(blocks, range) {
                let b = copy.block;
                if self.hash != b.hash || self.data.len() as u64 != b.len {
                    if let Some((_, data)) = self.spare.take_if(|(hash, _)| hash == &b.hash) {
                        ensure!(data.len() as u64 == b.len, "reconstruction length");
                        self.data = data;
                        self.stats.reconstructed += 1;
                    } else if read_available(&object(p, &b.hash)?, &b.hash, b.len, &mut self.data)?
                    {
                        self.stats.reads += 1;
                        self.stats.verified_bytes += b.len;
                    } else {
                        self.data = Vec::new();
                        let (data, reads, verified) =
                            crate::protection::recover(p, self.manifest, &b.hash, &mut self.spare)?;
                        ensure!(data.len() as u64 == b.len, "reconstruction length");
                        self.data = data;
                        self.stats.reads += reads;
                        self.stats.verified_bytes += verified;
                        self.stats.reconstructed += 1;
                    }
                    self.hash.clone_from(&b.hash);
                }
                let data = &self.data[copy.src];
                let pos = offset + copy.dst;
                ensure!(
                    pos.checked_add(data.len())
                        .is_some_and(|end| end <= dst.bytes as usize),
                    "invalid destination"
                );
                // The ABI guarantees exclusive storage. All offsets are relative
                // to the contiguous local tensor, never to a global allocation.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr(),
                        (ptr + pos) as *mut u8,
                        data.len(),
                    );
                }
                self.stats.copies += 1;
                self.stats.useful_bytes += data.len() as u64;
            }
            Ok(())
        })
    }
}

pub fn restore(p: &Path, m: &Manifest, views: &[View]) -> Result<Stats> {
    let layouts = views
        .iter()
        .map(|v| v.layout(&m.schema))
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
        manifest: m,
        hash: String::new(),
        data: vec![],
        stats: Stats::default(),
        spare: None,
    };
    for (v, dst) in views.iter().zip(layouts) {
        if dst.bytes == 0 {
            continue;
        }
        let spec = &m.schema[&v.name];
        let before = reader.stats.useful_bytes;
        match &m.index[&v.name] {
            Partition::Flat(blocks) => {
                reader.scatter(p, blocks, &Layout::flat(0..spec.bytes()?), &dst, v.ptr)?
            }
            Partition::Packed { tiles } => {
                for tile in tiles {
                    if let (Some(o), Some(s)) = (&v.origin, &v.shape)
                        && (0..o.len()).any(|i| {
                            o[i] + s[i] <= tile.origin[i] || tile.origin[i] + tile.shape[i] <= o[i]
                        })
                    {
                        continue;
                    }
                    let src = Layout::tile(spec, &tile.origin, &tile.shape)?;
                    reader.scatter(p, &tile.blocks, &src, &dst, v.ptr)?;
                }
            }
        }
        ensure!(
            reader.stats.useful_bytes - before == dst.bytes,
            "incomplete scatter"
        );
    }
    Ok(reader.stats)
}
