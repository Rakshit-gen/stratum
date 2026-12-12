//! Two syndrome accumulators over GF(256), polynomial x^8+x^4+x^3+x^2+1.
//! Data columns are (1, i+1), followed by (1, 0) and (0, 1).
use anyhow::{Result, ensure};

fn mul(mut a: u8, mut b: u8) -> u8 {
    let mut out = 0;
    while b != 0 {
        if b & 1 != 0 {
            out ^= a;
        }
        a = (a << 1) ^ if a & 0x80 != 0 { 0x1d } else { 0 };
        b >>= 1;
    }
    out
}

fn inverse(x: u8) -> u8 {
    debug_assert_ne!(x, 0);
    // x^254 in the multiplicative group of order 255.
    let mut acc = x;
    for _ in 0..6 {
        acc = mul(mul(acc, acc), x);
    }
    mul(acc, acc)
}

fn table(c: u8) -> [u8; 256] {
    std::array::from_fn(|v| mul(v as u8, c))
}
fn column(i: usize, k: usize) -> (u8, u8) {
    if i < k {
        (1, (i + 1) as u8)
    } else if i == k {
        (1, 0)
    } else {
        (0, 1)
    }
}

pub struct Syndromes {
    pub p: Vec<u8>,
    pub q: Vec<u8>,
    k: usize,
}
impl Syndromes {
    pub fn new(k: usize, len: usize) -> Self {
        assert!((1..=255).contains(&k));
        Self {
            p: vec![0; len],
            q: vec![0; len],
            k,
        }
    }
    pub fn add(&mut self, i: usize, data: &[u8]) {
        let (a, b) = column(i, self.k);
        if a != 0 {
            for (out, v) in self.p.iter_mut().zip(data) {
                *out ^= v;
            }
        }
        if b != 0 {
            let lut = table(b);
            for (out, &v) in self.q.iter_mut().zip(data) {
                *out ^= lut[v as usize];
            }
        }
    }
    // The residual syndromes equal the contributions of the missing columns.
    // A second, known-zero unknown lets us use the same solve for one loss.
    pub fn solve(mut self, missing: &[usize]) -> Result<Vec<Vec<u8>>> {
        ensure!(
            (1..=2).contains(&missing.len()),
            "expected one or two erasures"
        );
        let i = missing[0];
        let j = missing
            .get(1)
            .copied()
            .unwrap_or(if i == self.k { self.k + 1 } else { self.k });
        ensure!(
            i != j && i <= self.k + 1 && j <= self.k + 1,
            "invalid erasure positions"
        );
        let (a, b) = column(i, self.k);
        let (c, d) = column(j, self.k);
        let inv = inverse(mul(a, d) ^ mul(b, c));
        let [aa, bb, cc, dd] = [a, b, c, d].map(|v| table(mul(v, inv)));
        for (x, y) in self.p.iter_mut().zip(&mut self.q) {
            let (u, v) = (*x as usize, *y as usize);
            *x = dd[u] ^ cc[v];
            *y = bb[u] ^ aa[v];
        }
        let mut result = vec![self.p];
        if missing.len() == 2 {
            result.push(self.q);
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    #[test]
    fn format_vector() {
        // Q = 0x80 XOR (2 * 0x80) XOR (3 * 1). The high bit
        // reduces by 0x11d. The second byte has zero padding.
        let mut code = Syndromes::new(3, 2);
        code.add(0, &[0x80, 0x42]);
        code.add(1, &[0x80]);
        code.add(2, &[1]);
        assert_eq!(code.p, [1, 0x42]);
        assert_eq!(code.q, [0x9e, 0x42]);
    }
    #[test]
    fn field_inverses() {
        for x in 1..=255 {
            assert_eq!(mul(x, inverse(x)), 1);
        }
    }
    proptest! {
        #[test]
        fn two_losses(mut data in prop::collection::vec(prop::collection::vec(any::<u8>(),1..100),1..24), a in any::<usize>(), b in any::<usize>()){
            let k=data.len();
            let n=data.iter().map(Vec::len).max().unwrap();
            let mut encoder=Syndromes::new(k,n);
            for (i,d) in data.iter().enumerate(){encoder.add(i,d);}
            data.extend([encoder.p,encoder.q]);
            let mut missing=vec![a%(k+2),b%(k+2)];
            missing.dedup();
            let mut decoder=Syndromes::new(k,n);
            for (i,d) in data.iter().enumerate(){
                if !missing.contains(&i){decoder.add(i,d);}
            }
            for (i,mut got) in missing.iter().zip(decoder.solve(&missing).unwrap()){
                got.truncate(data[*i].len());
                prop_assert_eq!(&got,&data[*i]);
            }
        }
    }
}
