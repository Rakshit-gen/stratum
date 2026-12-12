//! A receipt is valid for one session and one attempt, regardless of filename.
use crate::{
    Index, Session,
    disk::{load, save},
    merge::{self, Cursor},
    plan::{Block, Partition},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{fs::File, io::Read, path::Path};

#[derive(Serialize, Deserialize, Debug, PartialEq)]
pub struct Worker {
    pub epoch: u64,
    pub rank: u32,
    #[serde(default)]
    pub attempt: u64,
    pub step: Option<u64>,
}

#[derive(Serialize, Deserialize)]
struct Receipt {
    session: [u8; 16],
    worker: Worker,
    index: Index,
}

pub fn session_id() -> Result<[u8; 16]> {
    let mut id = [0; 16];
    File::open("/dev/urandom")?.read_exact(&mut id)?;
    Ok(id)
}

impl Session {
    pub fn attempt(&self, rank: u32) -> Result<u64> {
        ensure!(rank < self.world, "invalid rank");
        Ok(self.attempts.get(&rank).copied().unwrap_or(0))
    }

    pub fn worker(&self, epoch: u64, rank: u32) -> Result<Worker> {
        Ok(Worker {
            epoch,
            rank,
            attempt: self.attempt(rank)?,
            step: self.step,
        })
    }
}

impl Worker {
    pub fn name(&self) -> String {
        let name = format!("rank-{}-{}", self.epoch, self.rank);
        if self.attempt == 0 {
            name
        } else {
            format!("{name}-{}", self.attempt)
        }
    }

    pub fn publish(self, p: &Path, s: &Session, index: Index) -> Result<()> {
        let name = self.name();
        if let Some(session) = s.receipt_id {
            if s.stream
                && s.stripe_width.is_none()
                && s.paged != Some(false)
                && index
                    .values()
                    .all(|part| matches!(part, Partition::Flat(_)))
            {
                return merge::write(p, s, &self, session, index);
            }
            save(
                p,
                &name,
                &Receipt {
                    session,
                    worker: self,
                    index,
                },
            )?;
        } else {
            save(p, &name, &index)?;
        }
        Ok(())
    }

    pub fn visit(
        &self,
        p: &Path,
        s: &Session,
        mut visit: impl FnMut(&Block) -> Result<()>,
    ) -> Result<()> {
        if let Some(mut cursor) = Cursor::open(p, s, self)? {
            while let Some(row) = cursor.next()? {
                ensure!(row.tensor < s.schema.len(), "unknown tensor ordinal");
                visit(&row.block())?;
            }
        } else {
            for b in self.json(p, s)?.values().flat_map(Partition::blocks) {
                visit(b)?;
            }
        }
        Ok(())
    }

    pub fn read(&self, p: &Path, s: &Session) -> Result<Index> {
        let Some(mut cursor) = Cursor::open(p, s, self)? else {
            return self.json(p, s);
        };
        let keys: Vec<_> = s.schema.keys().collect();
        let mut index = Index::new();
        while let Some(row) = cursor.next()? {
            let name = keys.get(row.tensor).context("unknown tensor ordinal")?;
            let part = index
                .entry((*name).clone())
                .or_insert_with(|| Partition::Flat(vec![]));
            if let Partition::Flat(v) = part {
                v.push(row.block());
            }
        }
        Ok(index)
    }

    fn json(&self, p: &Path, s: &Session) -> Result<Index> {
        let path = p.join(self.name());
        if let Some(id) = s.receipt_id {
            let receipt: Receipt = load(&path)?;
            ensure!(
                id == receipt.session && self == &receipt.worker,
                "receipt identity mismatch for {}",
                self.name()
            );
            Ok(receipt.index)
        } else {
            load(&path)
        }
    }
}
