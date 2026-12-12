#![no_main]
use libfuzzer_sys::fuzz_target;

#[allow(dead_code)]
#[path = "../../src/plan.rs"]
mod plan;
use plan::{Block, plan};

fuzz_target!(|data: &[u8]| fuzz_ranges(data));

pub fn fuzz_ranges(input: &[u8]) {
    let [lo, hi, shift, tail @ ..] = input else {
        return;
    };
    let mut end = 0;
    let mut blocks = Vec::new();
    for &v in tail.iter().take(256) {
        let len = 1 + u64::from(v);
        blocks.push(Block {
            start: end,
            len,
            hash: String::new(),
        });
        end += len;
    }
    let base = if shift & 1 == 1 { u64::MAX - end } else { 0 };
    for b in &mut blocks {
        b.start += base;
    }
    let first = base + u64::from(*lo.min(hi)) * end / 255;
    let last = base + u64::from(*lo.max(hi)) * end / 255;
    let mut cursor = first;
    for c in plan(&blocks, first..last) {
        assert_eq!(c.block.start + c.src.start as u64, cursor);
        assert_eq!(c.dst as u64, cursor - first);
        assert!(!c.src.is_empty() && c.src.end as u64 <= c.block.len);
        cursor += c.src.len() as u64;
    }
    assert_eq!(cursor, last);
}
