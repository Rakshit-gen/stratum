use crate::layout::Layout;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, ops::Range};

pub type Schema = BTreeMap<String, Spec>;
#[derive(Clone, Serialize, Deserialize)]
pub struct Spec {
    pub shape: Vec<u64>,
    pub dtype: String,
}
impl Spec {
    pub fn width(&self) -> Result<u64> {
        Ok(match self.dtype.as_str() {
            "bool" | "uint8" | "int8" => 1,
            "bfloat16" | "float16" | "int16" => 2,
            "float32" | "int32" => 4,
            "float64" | "int64" | "complex64" => 8,
            "complex128" => 16,
            _ => anyhow::bail!("unsupported dtype {}", self.dtype),
        })
    }
    pub fn bytes(&self) -> Result<u64> {
        self.shape.iter().try_fold(self.width()?, |a, b| {
            a.checked_mul(*b).context("shape overflow")
        })
    }
}

#[derive(Deserialize)]
pub struct View {
    pub name: String,
    pub start: u64,
    pub origin: Option<Vec<u64>>,
    pub shape: Option<Vec<u64>>,
    pub dtype: String,
    pub ptr: usize,
    pub size: usize,
}
impl View {
    pub fn layout(&self, s: &Schema) -> Result<Layout> {
        let t = s.get(&self.name).context("unknown tensor")?;
        let w = t.width()?;
        ensure!(
            self.dtype == t.dtype && (self.size as u64).is_multiple_of(w),
            "dtype or alignment"
        );
        ensure!(
            self.size <= isize::MAX as usize
                && (self.size == 0 || self.ptr != 0)
                && self.ptr.checked_add(self.size).is_some(),
            "invalid buffer"
        );
        if let (Some(origin), Some(shape)) = (&self.origin, &self.shape) {
            let layout = Layout::tile(t, origin, shape)?;
            ensure!(
                self.start == 0 && layout.bytes == self.size as u64,
                "tile size mismatch"
            );
            return Ok(layout);
        }
        ensure!(
            self.origin.is_none() && self.shape.is_none(),
            "missing geometry"
        );
        let a = self.start.checked_mul(w).context("offset overflow")?;
        let b = a.checked_add(self.size as u64).context("end overflow")?;
        ensure!(b <= t.bytes()?, "outside tensor");
        Ok(Layout::flat(a..b))
    }
}

#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct Block {
    pub start: u64,
    pub len: u64,
    pub hash: String,
}
#[derive(Serialize, Deserialize)]
pub struct Tile {
    pub origin: Vec<u64>,
    pub shape: Vec<u64>,
    pub blocks: Vec<Block>,
}

#[derive(Serialize, Deserialize)]
#[serde(untagged)]
pub enum Partition {
    Flat(Vec<Block>),
    Packed { tiles: Vec<Tile> },
}

pub type Index = BTreeMap<String, Partition>;
pub const MAX: u64 = 16 << 20;

impl Partition {
    pub fn merge(&mut self, other: Self) -> Result<()> {
        match (self, other) {
            (Self::Flat(a), Self::Flat(b)) => a.extend(b),
            (Self::Packed { tiles: a }, Self::Packed { tiles: b }) => a.extend(b),
            _ => anyhow::bail!("mixed flat and rectangular shards of one tensor"),
        }
        Ok(())
    }
    pub fn sort(&mut self) {
        match self {
            Self::Flat(v) => v.sort_unstable_by_key(|b| b.start),
            Self::Packed { tiles } => tiles.sort_unstable_by(|a, b| a.origin.cmp(&b.origin)),
        }
    }
    pub fn blocks(&self) -> impl Iterator<Item = &Block> {
        let (flat, tiles): (&[Block], &[Tile]) = match self {
            Self::Flat(v) => (v, &[]),
            Self::Packed { tiles } => (&[], tiles),
        };
        flat.iter().chain(tiles.iter().flat_map(|t| &t.blocks))
    }
}

pub fn insert(index: &mut Index, name: String, part: Partition) -> Result<()> {
    use std::collections::btree_map::Entry;
    match index.entry(name) {
        Entry::Occupied(mut e) => e.get_mut().merge(part),
        Entry::Vacant(e) => {
            e.insert(part);
            Ok(())
        }
    }
}

fn coverage(name: &str, blocks: &[Block], bytes: u64, width: u64) -> Result<()> {
    let mut next = 0;
    for b in blocks {
        ensure!(
            b.start == next && (1..=MAX).contains(&b.len) && b.len % width == 0,
            "invalid coverage for {name} at {next}"
        );
        next = next.checked_add(b.len).context("range overflow")?;
    }
    ensure!(next == bytes, "incomplete {name}");
    Ok(())
}

fn tiles_cover(name: &str, t: &Spec, tiles: &[Tile]) -> Result<()> {
    let mut bytes = 0u64;
    for tile in tiles {
        let local = Layout::tile(t, &tile.origin, &tile.shape)?;
        ensure!(local.bytes > 0, "empty tile in manifest");
        coverage(name, &tile.blocks, local.bytes, t.width()?)?;
        bytes = bytes.checked_add(local.bytes).context("volume overflow")?;
    }
    ensure!(bytes == t.bytes()?, "incomplete coverage for {name}");
    if tiles.len() < 2 {
        return Ok(());
    }
    // Sweep the axis with the most distinct starts to prune disjoint pairs.
    let axis = (0..t.shape.len())
        .max_by_key(|&i| {
            tiles
                .iter()
                .map(|a| a.origin[i])
                .collect::<std::collections::BTreeSet<_>>()
                .len()
        })
        .context("overlapping scalars")?;
    let mut sorted: Vec<_> = tiles.iter().collect();
    sorted.sort_unstable_by_key(|a| a.origin[axis]);
    for (i, a) in sorted.iter().enumerate() {
        for b in &sorted[i + 1..] {
            if b.origin[axis] >= a.origin[axis] + a.shape[axis] {
                break;
            }
            ensure!(
                (0..t.shape.len()).any(|j| a.origin[j] + a.shape[j] <= b.origin[j]
                    || b.origin[j] + b.shape[j] <= a.origin[j]),
                "overlapping coverage for {name}"
            );
        }
    }
    Ok(())
}

pub fn validate(s: &Schema, index: &Index) -> Result<()> {
    ensure!(index.keys().all(|k| s.contains_key(k)), "extra tensor");
    for (name, t) in s {
        match index.get(name) {
            Some(Partition::Flat(v)) => coverage(name, v, t.bytes()?, t.width()?)?,
            Some(Partition::Packed { tiles }) => tiles_cover(name, t, tiles)?,
            None => ensure!(t.bytes()? == 0, "incomplete {name}"),
        }
    }
    Ok(())
}

pub struct CopyRange<'a> {
    pub block: &'a Block,
    pub src: Range<usize>,
    pub dst: usize,
}
// Blocks are validated and sorted once before planning any local views.
pub fn plan(blocks: &[Block], want: Range<u64>) -> impl Iterator<Item = CopyRange<'_>> {
    let first = blocks.partition_point(|b| b.start + b.len <= want.start);
    blocks[first..]
        .iter()
        .take_while(move |b| b.start < want.end && want.start < want.end)
        .map(move |b| {
            let lo = b.start.max(want.start);
            let hi = (b.start + b.len).min(want.end);
            CopyRange {
                block: b,
                src: (lo - b.start) as usize..(hi - b.start) as usize,
                dst: (lo - want.start) as usize,
            }
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    proptest! {
    #[test]
    fn dense_oracle(widths in prop::collection::vec(1u64..80,1..90),a in any::<u16>(),b in any::<u16>()){
    let mut n=0;
    let blocks:Vec<_>=widths.into_iter().map(|len|{n+=len;Block{start:n-len,len,hash:String::new()}}).collect();
    let x=a as u64%(n+1);let y=b as u64%(n+1);
    let r=x.min(y)..x.max(y);
    let mut out=vec![u64::MAX;(r.end-r.start) as usize];
    for c in plan(&blocks,r.clone()){
    for (i,j) in c.src.enumerate(){out[c.dst+i]=c.block.start+j as u64;}
    }
    prop_assert_eq!(out,r.collect::<Vec<_>>());
    }
    }
}
