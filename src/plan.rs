use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, ops::Range};

pub type Schema = BTreeMap<String, Spec>;
#[derive(Serialize, Deserialize)]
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
    pub dtype: String,
    pub ptr: usize,
    pub size: usize,
}
impl View {
    pub fn range(&self, s: &Schema) -> Result<Range<u64>> {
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
        let a = self.start.checked_mul(w).context("offset overflow")?;
        let b = a.checked_add(self.size as u64).context("end overflow")?;
        ensure!(b <= t.bytes()?, "outside tensor");
        Ok(a..b)
    }
}

#[derive(Serialize, Deserialize, Debug)]
pub struct Block {
    pub start: u64,
    pub len: u64,
    pub hash: String,
}
pub type Index = BTreeMap<String, Vec<Block>>;
pub const MAX: u64 = 16 << 20;
pub fn validate(s: &Schema, index: &Index) -> Result<()> {
    ensure!(index.keys().all(|k| s.contains_key(k)), "extra tensor");
    for (name, t) in s {
        let mut next = 0;
        for b in index.get(name).into_iter().flatten() {
            ensure!(
                b.start == next && (1..=MAX).contains(&b.len) && b.len % t.width()? == 0,
                "invalid coverage for {name} at {next}"
            );
            next = next.checked_add(b.len).context("range overflow")?;
        }
        ensure!(next == t.bytes()?, "incomplete {name}");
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
