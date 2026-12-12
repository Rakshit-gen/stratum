#![no_main]
use libfuzzer_sys::fuzz_target;
#[path = "../../src/codec.rs"]
mod codec;

#[allow(dead_code)]
#[path = "../../src/layout.rs"]
mod layout;
#[allow(dead_code)]
#[path = "../../src/plan.rs"]
mod plan;
use plan::{Block, plan};

fuzz_target!(|data: &[u8]| {
    fuzz_ranges(data);
    fuzz_tiles(data);
    fuzz_parity(data);
});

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

// Independent 2D reference. Small irregular rectangles exercise both ends of
// each run, including zero-sized shards at the edge of a tensor.
fn fuzz_tiles(data: &[u8]) {
    use layout::Layout;
    use plan::Spec;
    if data.len() < 10 {
        return;
    }
    let rows = 1 + u64::from(data[0] % 32);
    let cols = 1 + u64::from(data[1] % 32);
    let spec = Spec {
        shape: vec![rows, cols],
        dtype: "uint8".into(),
    };
    let tile = |bytes: &[u8]| {
        let y = u64::from(bytes[0]) % (rows + 1);
        let x = u64::from(bytes[1]) % (cols + 1);
        let h = u64::from(bytes[2]) % (rows - y + 1);
        let w = u64::from(bytes[3]) % (cols - x + 1);
        let layout = Layout::tile(&spec, &[y, x], &[h, w]).unwrap();
        (layout, y, x, h, w)
    };
    let (a, y, x, h, w) = tile(&data[2..]);
    let (b, i, j, r, c) = tile(&data[6..]);
    let mut got = vec![None; (r * c) as usize];
    a.intersect(&b, |region, offset| {
        for (n, k) in region.enumerate() {
            assert!(got[offset + n].replace(k).is_none());
        }
        Ok(())
    })
    .unwrap();
    for (k, value) in got.into_iter().enumerate() {
        let (row, col) = (i + k as u64 / c, j + k as u64 % c);
        let expected = ((y..y + h).contains(&row) && (x..x + w).contains(&col))
            .then(|| (row - y) * w + col - x);
        assert_eq!(value, expected);
    }
}

fn fuzz_parity(data: &[u8]) {
    let [k, a, b, tail @ ..] = data else { return };
    let k = 1 + *k as usize % 16;
    let mut inputs: Vec<_> = (0..k)
        .map(|i| {
            tail.iter()
                .skip(i)
                .step_by(k)
                .take(64)
                .copied()
                .collect::<Vec<_>>()
        })
        .collect();
    let n = inputs[0].len();
    let mut encoder = codec::Syndromes::new(k, n);
    for (i, d) in inputs.iter().enumerate() {
        encoder.add(i, d);
    }
    inputs.extend([encoder.p, encoder.q]);
    let mut losses = vec![*a as usize % (k + 2), *b as usize % (k + 2)];
    losses.dedup();
    let mut decoder = codec::Syndromes::new(k, n);
    for (i, d) in inputs.iter().enumerate() {
        if !losses.contains(&i) {
            decoder.add(i, d);
        }
    }
    for (&i, bytes) in losses.iter().zip(decoder.solve(&losses).unwrap()) {
        assert_eq!(inputs[i], bytes[..inputs[i].len()]);
    }
}
