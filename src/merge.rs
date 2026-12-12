//! SFR1 rank streams. A record is (schema ordinal, length, start, BLAKE3).
//! Numeric fields are little endian. The final digest covers header and rows.
use crate::{
    Session,
    disk::{fault, sync, temporary},
    plan::*,
    receipt::Worker,
};
use anyhow::{Context, Result, ensure};
use std::{
    cmp::Reverse,
    collections::BinaryHeap,
    fs::{self, File},
    io::{BufWriter, Write},
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
};

const MAGIC: &[u8; 4] = b"SFR1";
const SIZE: usize = 48;
const BATCH: usize = 64;
const PINNED_RANKS: u32 = 8;

fn header(id: [u8; 16], w: &Worker) -> Vec<u8> {
    let mut v = MAGIC.to_vec();
    v.extend(id);
    v.extend(w.epoch.to_le_bytes());
    v.extend(w.rank.to_le_bytes());
    v.extend(w.attempt.to_le_bytes());
    v.push(u8::from(w.step.is_some()));
    v.extend(w.step.unwrap_or_default().to_le_bytes());
    v
}

pub fn write(p: &Path, s: &Session, w: &Worker, id: [u8; 16], mut index: Index) -> Result<()> {
    let (tmp, file) = temporary(p)?;
    let mut out = BufWriter::new(file);
    let mut hash = blake3::Hasher::new();
    let head = header(id, w);
    hash.update(&head);
    out.write_all(&head)?;
    for (ordinal, name) in s.schema.keys().enumerate() {
        let Some(part) = index.remove(name) else {
            continue;
        };
        let Partition::Flat(mut blocks) = part else {
            anyhow::bail!("expected flat blocks")
        };
        blocks.sort_unstable_by_key(|b| b.start);
        for b in blocks {
            let mut row = [0u8; SIZE];
            row[..4].copy_from_slice(&u32::try_from(ordinal)?.to_le_bytes());
            row[4..8].copy_from_slice(&u32::try_from(b.len)?.to_le_bytes());
            row[8..16].copy_from_slice(&b.start.to_le_bytes());
            row[16..].copy_from_slice(blake3::Hash::from_hex(&b.hash)?.as_bytes());
            hash.update(&row);
            out.write_all(&row)?;
        }
    }
    ensure!(index.is_empty(), "unknown tensor in receipt");
    fault("before_receipt_digest");
    out.write_all(hash.finalize().as_bytes())?;
    out.flush()?;
    sync(out.get_ref())?;
    let result = fs::hard_link(&tmp, p.join(w.name()));
    fs::remove_file(tmp)?;
    result?;
    sync(&File::open(p)?)?;
    Ok(())
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
pub struct Row {
    pub tensor: usize,
    pub start: u64,
    len: u32,
    digest: [u8; 32],
}
impl Row {
    pub fn block(&self) -> Block {
        Block {
            start: self.start,
            len: self.len.into(),
            hash: blake3::Hash::from_bytes(self.digest).to_hex().to_string(),
        }
    }
}

pub struct Cursor {
    file: Option<File>,
    path: PathBuf,
    offset: u64,
    remaining: u64,
    hash: blake3::Hasher,
    rows: Vec<[u8; SIZE]>,
    pos: usize,
    previous: Option<(usize, u64)>,
}

impl Cursor {
    pub fn open(p: &Path, s: &Session, w: &Worker) -> Result<Option<Self>> {
        if !s.stream {
            return Ok(None);
        }
        let Some(id) = s.receipt_id else {
            return Ok(None);
        };
        let path = p.join(w.name());
        let f = File::open(&path).with_context(|| format!("reading {}", path.display()))?;
        let mut magic = [0; 4];
        f.read_exact_at(&mut magic, 0)?;
        if &magic != MAGIC {
            return Ok(None);
        }
        let expected = header(id, w);
        let mut actual = vec![0; expected.len()];
        f.read_exact_at(&mut actual, 0)?;
        ensure!(
            expected == actual,
            "receipt identity mismatch for {}",
            w.name()
        );
        let offset = actual.len() as u64;
        let bytes = f
            .metadata()?
            .len()
            .checked_sub(offset + 32)
            .context("truncated receipt")?;
        ensure!(bytes.is_multiple_of(SIZE as u64), "misaligned receipt");
        let mut hash = blake3::Hasher::new();
        hash.update(&actual);
        let mut cursor = Self {
            file: None,
            path,
            offset,
            remaining: bytes / SIZE as u64,
            hash,
            rows: vec![],
            pos: 0,
            previous: None,
        };
        if cursor.remaining == 0 {
            cursor.finish(&f)?;
        } else if w.rank < PINNED_RANKS {
            cursor.file = Some(f);
        }
        Ok(Some(cursor))
    }

    fn finish(&self, f: &File) -> Result<()> {
        let mut digest = [0u8; 32];
        f.read_exact_at(&mut digest, self.offset)?;
        ensure!(
            f.metadata()?.len() == self.offset + 32 && self.hash.finalize().as_bytes() == &digest,
            "receipt checksum mismatch for {}",
            self.path.display()
        );
        Ok(())
    }

    fn refill(&mut self) -> Result<()> {
        // The directory lock pins the session. Keep a fixed descriptor
        // budget across ranks, reopening overflow streams per batch.
        let reopened;
        let f = match &self.file {
            Some(file) => file,
            None => {
                reopened = File::open(&self.path)?;
                &reopened
            }
        };
        let n = self.remaining.min(BATCH as u64) as usize;
        self.rows.resize(n, [0; SIZE]);
        f.read_exact_at(self.rows.as_flattened_mut(), self.offset)?;
        self.hash.update(self.rows.as_flattened());
        self.offset += (n * SIZE) as u64;
        self.remaining -= n as u64;
        self.pos = 0;
        if self.remaining == 0 {
            self.finish(f)?;
            self.file = None;
        }
        Ok(())
    }

    pub fn next(&mut self) -> Result<Option<Row>> {
        if self.pos == self.rows.len() {
            if self.remaining == 0 {
                return Ok(None);
            }
            self.refill()?;
        }
        let raw = &self.rows[self.pos];
        self.pos += 1;
        let row = Row {
            tensor: u32::from_le_bytes(raw[..4].try_into()?) as usize,
            start: u64::from_le_bytes(raw[8..16].try_into()?),
            len: u32::from_le_bytes(raw[4..8].try_into()?),
            digest: raw[16..].try_into()?,
        };
        let key = (row.tensor, row.start);
        ensure!(
            self.previous.is_none_or(|prev| prev <= key),
            "unsorted rank receipt"
        );
        self.previous = Some(key);
        Ok(Some(row))
    }
}

pub struct Merge {
    cursors: Vec<Cursor>,
    heap: BinaryHeap<Reverse<(Row, usize)>>,
}

impl Merge {
    pub fn open(p: &Path, epoch: u64, s: &Session) -> Result<Option<Self>> {
        if s.paged == Some(false) || s.receipt_id.is_none() {
            return Ok(None);
        }
        let mut cursors = vec![];
        let mut count = 0u64;
        for rank in 0..s.world {
            let Some(c) = Cursor::open(p, s, &s.worker(epoch, rank)?)? else {
                return Ok(None);
            };
            count = count.saturating_add(c.remaining);
            cursors.push(c);
        }
        if s.paged.is_none() && s.schema.len() < 128 && count < 256 {
            return Ok(None);
        }
        let mut heap = BinaryHeap::new();
        for (rank, c) in cursors.iter_mut().enumerate() {
            if let Some(row) = c.next()? {
                heap.push(Reverse((row, rank)));
            }
        }
        Ok(Some(Self { cursors, heap }))
    }

    fn next_for(&mut self, tensor: usize) -> Result<Option<Block>> {
        if !self
            .heap
            .peek()
            .is_some_and(|Reverse((r, _))| r.tensor == tensor)
        {
            return Ok(None);
        }
        let Reverse((row, rank)) = self.heap.pop().context("empty merge heap")?;
        if let Some(next) = self.cursors[rank].next()? {
            self.heap.push(Reverse((next, rank)));
        }
        Ok(Some(row.block()))
    }
    pub fn tensor(
        &mut self,
        ordinal: usize,
        key: &str,
        spec: &Spec,
        mut visit: impl FnMut(Block) -> Result<()>,
    ) -> Result<()> {
        let (width, bytes) = (spec.width()?, spec.bytes()?);
        let mut next = 0;
        while let Some(b) = self.next_for(ordinal)? {
            next = b.advance(key, next, width)?;
            ensure!(next <= bytes, "invalid coverage for {key}");
            visit(b)?;
        }
        ensure!(next == bytes, "incomplete {key}");
        Ok(())
    }

    // Bind both passes to the same ordered set of authenticated receipts.
    pub fn finish(self) -> Result<blake3::Hash> {
        ensure!(self.heap.is_empty(), "unknown tensor ordinal");
        let mut digest = blake3::Hasher::new();
        for cursor in self.cursors {
            digest.update(cursor.hash.finalize().as_bytes());
        }
        Ok(digest.finalize())
    }
}
