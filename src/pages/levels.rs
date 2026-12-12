//! SPG1 serializes each complete tree level before the next. Keep a small
//! prefix in memory, spilling complete groups of links to an unlinked file.
use super::{FANOUT, Link, Writer};
use crate::disk::{fault, temporary};
use anyhow::{Context, Result, ensure};
use std::{
    fs::{self, File},
    io::{Read, Seek, Write},
    path::Path,
};

const LIMIT: usize = FANOUT * 8;
type Entry = (u64, Link);

#[derive(Default)]
pub(super) struct Level {
    tail: Vec<Entry>,
    spill: Option<(File, blake3::Hasher)>,
}

impl Level {
    pub(super) fn push(&mut self, dir: &Path, entry: Entry) -> Result<()> {
        if self.tail.len() == LIMIT {
            if self.spill.is_none() {
                let (tmp, file) = temporary(dir)?;
                fs::remove_file(tmp)?;
                self.spill = Some((file, blake3::Hasher::new()));
            }
            let (file, hash) = self.spill.as_mut().context("missing level file")?;
            let batch = serde_json::to_vec(&self.tail)?;
            let len = u32::try_from(batch.len())?.to_le_bytes();
            hash.update(&len).update(&batch);
            file.write_all(&len)?;
            file.write_all(&batch)?;
            self.tail.clear();
            fault("level_spill");
        }
        self.tail.push(entry);
        Ok(())
    }

    fn parents(&mut self, dir: &Path, w: &mut Writer, batch: &[Entry]) -> Result<()> {
        for group in batch.chunks(FANOUT) {
            let height = group[0].1.height.checked_add(1).context("invalid height")?;
            self.push(dir, (group[0].0, w.page(group, height)?))?;
        }
        Ok(())
    }

    pub(super) fn finish(mut self, dir: &Path, w: &mut Writer) -> Result<Link> {
        while let Some((mut file, expected)) = self.spill.take() {
            let mut parent = Level::default();
            file.rewind()?;
            let mut remaining = file.metadata()?.len();
            let mut hash = blake3::Hasher::new();
            while remaining > 0 {
                let mut len = [0; 4];
                file.read_exact(&mut len)?;
                let n = u32::from_le_bytes(len);
                ensure!(n <= 128 * 1024, "oversized link batch");
                remaining = remaining
                    .checked_sub(u64::from(n) + 4)
                    .context("short level file")?;
                let mut buf = vec![0; n as usize];
                file.read_exact(&mut buf)?;
                hash.update(&len).update(&buf);
                let batch: Vec<Entry> = serde_json::from_slice(&buf)?;
                ensure!(batch.len() == LIMIT, "invalid link batch");
                parent.parents(dir, w, &batch)?;
            }
            ensure!(
                hash.finalize() == expected.finalize(),
                "level checksum mismatch"
            );
            parent.parents(dir, w, &self.tail)?;
            self = parent;
        }
        w.tree(self.tail)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{collections::BTreeMap, io::BufWriter, os::unix::fs::FileExt};

    #[test]
    fn reject_parseable_spill_corruption() -> Result<()> {
        let dir = std::env::temp_dir();
        let (path, file) = temporary(&dir)?;
        fs::remove_file(path)?;
        let mut writer = Writer {
            out: BufWriter::new(file),
            offset: 0,
            membership: BTreeMap::new(),
        };
        let mut level = Level::default();
        for n in 0..=LIMIT {
            level.push(&dir, (n as u64, writer.page(&n, 0)?))?;
        }
        let (file, _) = level.spill.as_ref().unwrap();
        // Flip one hex digit inside a link digest. The JSON still decodes.
        let mut prefix = [0; 128];
        file.read_exact_at(&mut prefix, 0)?;
        let pos = prefix.windows(8).position(|p| p == br#""hash":""#).unwrap() + 8;
        file.write_all_at(if prefix[pos] == b'0' { b"1" } else { b"0" }, pos as u64)?;
        assert_eq!(
            level.finish(&dir, &mut writer).err().unwrap().to_string(),
            "level checksum mismatch"
        );
        Ok(())
    }
}
