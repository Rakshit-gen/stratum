//! A dense local buffer maps to ordered, disjoint runs of global bytes.
use crate::plan::Spec;
use anyhow::{Context, Result, ensure};
use std::ops::Range;

#[derive(Debug)]
pub struct Layout {
    base: u64,
    run: u64,
    pub bytes: u64,
    // Innermost split dimension first. Each pair is (local extent, global byte stride).
    axes: Vec<(u64, u64)>,
}

impl Layout {
    pub fn flat(range: Range<u64>) -> Self {
        let bytes = range.end - range.start;
        Self {
            base: range.start,
            run: bytes,
            bytes,
            axes: vec![],
        }
    }

    pub fn tile(spec: &Spec, origin: &[u64], shape: &[u64]) -> Result<Self> {
        ensure!(
            origin.len() == spec.shape.len() && shape.len() == origin.len(),
            "tile rank mismatch"
        );
        for ((&start, &len), &n) in origin.iter().zip(shape).zip(&spec.shape) {
            ensure!(start <= n && len <= n - start, "tile outside tensor");
        }
        spec.bytes()?;
        if shape.contains(&0) {
            return Ok(Self::flat(0..0));
        }
        // With nonzero extents, each intermediate is bounded by global bytes.
        let mut stride = spec.width()?;
        let mut out = Self {
            base: 0,
            run: stride,
            bytes: stride,
            axes: vec![],
        };
        for i in (0..shape.len()).rev() {
            out.base += origin[i] * stride;
            out.bytes *= shape[i];
            if out.run == stride {
                out.run *= shape[i];
            } else if shape[i] > 1 {
                out.axes.push((shape[i], stride));
            }
            stride *= spec.shape[i];
        }
        Ok(out)
    }

    fn at(&self, mut row: u64) -> u64 {
        let mut pos = self.base;
        for &(n, stride) in &self.axes {
            pos += (row % n) * stride;
            row /= n;
        }
        pos
    }

    // First run whose end is strictly after 'byte'.
    fn seek(&self, byte: u64) -> u64 {
        if self.bytes == 0 {
            return 0;
        }
        let (mut lo, mut hi) = (0, self.bytes / self.run);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.at(mid) + self.run <= byte {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// Emit (packed source byte range, packed destination offset).
    pub fn intersect(
        &self,
        dst: &Self,
        mut emit: impl FnMut(Range<u64>, usize) -> Result<()>,
    ) -> Result<()> {
        if self.bytes == 0 || dst.bytes == 0 {
            return Ok(());
        }
        let (mut a, mut b) = (self.seek(dst.base), dst.seek(self.base));
        while a < self.bytes / self.run && b < dst.bytes / dst.run {
            let (x, y) = (self.at(a), dst.at(b));
            let (end_x, end_y) = (x + self.run, y + dst.run);
            let lo = x.max(y);
            let hi = end_x.min(end_y);
            if lo < hi {
                let src = a * self.run + (lo - x);
                let offset = b * dst.run + (lo - y);
                emit(
                    src..src + (hi - lo),
                    offset.try_into().context("local offset overflow")?,
                )?;
            }
            if end_x <= end_y {
                a += 1;
            }
            if end_y <= end_x {
                b += 1;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    // Enumerate every element independently of the run-based implementation.
    fn dense(shape: &[u64], origin: &[u64], size: &[u64]) -> Vec<u64> {
        (0..shape.iter().product::<u64>())
            .filter(|&i| {
                let mut n = i;
                for j in (0..shape.len()).rev() {
                    let x = n % shape[j];
                    if x < origin[j] || x >= origin[j] + size[j] {
                        return false;
                    }
                    n /= shape[j];
                }
                true
            })
            .collect()
    }

    proptest! {
        #[test]
        fn rectangles_match_dense_oracle(
            dims in prop::collection::vec((1u64..7,any::<u8>(),any::<u8>(),any::<u8>(),any::<u8>()),0..6)
        ) {
            let spec=Spec{shape:dims.iter().map(|x|x.0).collect(),dtype:"float32".into()};
            let rect=|first:bool|{
                let (o,s):(Vec<_>,Vec<_>)=dims.iter().map(|&(n,a,b,c,d)|{
                    let (x,y)=if first{(a,b)}else{(c,d)};
                    let lo=x as u64%n;
                    (lo, 1+y as u64%(n-lo))
                }).unzip();
                (Layout::tile(&spec,&o,&s).unwrap(),dense(&spec.shape,&o,&s))
            };
            let (src,a)=rect(true);
            let (dst,b)=rect(false);
            let mut got=vec![None;b.len()];
            src.intersect(&dst,|r,pos|{
                for (j,i) in (r.start/4..r.end/4).enumerate(){
                    assert!(got[pos/4+j].replace(a[i as usize]).is_none());
                }
                Ok(())
            }).unwrap();
            let expected:Vec<_>=b.iter().map(|x|a.binary_search(x).ok().map(|i|a[i])).collect();
            prop_assert_eq!(got,expected);
        }
    }

    #[test]
    fn seek_near_end_of_virtual_petabyte_tensor() {
        let n = 1u64 << 48;
        let spec = Spec {
            shape: vec![n, 4],
            dtype: "uint8".into(),
        };
        let src = Layout::tile(&spec, &[0, 2], &[n, 1]).unwrap();
        let mut ranges = vec![];
        src.intersect(&Layout::flat(4 * n - 12..4 * n), |r, pos| {
            ranges.push((r, pos));
            Ok(())
        })
        .unwrap();
        assert_eq!(
            ranges,
            vec![(n - 3..n - 2, 2), (n - 2..n - 1, 6), (n - 1..n, 10)]
        );
    }
}
