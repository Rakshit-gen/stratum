//! SPG1. Ordered child links hold minimum keys. The last 12 bytes are a
//! little-endian root length and magic. The catalog pins the root's digest.
mod levels;
mod scan;
use crate::{
    Manifest, Session,
    disk::{digest, fault, sync, temporary},
    merge::Merge,
    plan::*,
    protection::{self, Protection, Stripe},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{BufWriter, Write},
    os::unix::fs::FileExt,
    path::Path,
};

const FANOUT: usize = 32;
const MAGIC: &[u8; 4] = b"SPG1";
const FOOTER: u64 = 12;

#[derive(Serialize, Deserialize, Clone, PartialEq)]
pub struct Link {
    offset: u64,
    len: u64,
    height: u8,
    hash: String,
}

#[derive(Serialize, Deserialize)]
struct Root {
    version: u8,
    step: Option<u64>,
    names: Option<Link>,
    parity: Option<Parity>,
    bytes: u64,
}

type Directory = BTreeMap<String, (Spec, Parts)>;
#[derive(Serialize, Deserialize)]
pub enum Parts {
    Empty,
    Flat(Link),
    Inline(Leaf),
    Packed(Vec<Rectangle>),
}
#[derive(Serialize, Deserialize)]
pub struct Rectangle {
    pub origin: Vec<u64>,
    pub shape: Vec<u64>,
    pub blocks: Link,
}

#[derive(Serialize, Deserialize)]
struct Parity {
    width: usize,
    tree: Option<Link>,
}

#[derive(Serialize, Deserialize, Default)]
pub struct Leaf {
    pub blocks: Vec<Block>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stripes: Vec<usize>,
}

struct Writer {
    out: BufWriter<File>,
    offset: u64,
    membership: BTreeMap<String, usize>,
}
impl Writer {
    fn page(&mut self, object: &(impl Serialize + ?Sized), height: u8) -> Result<Link> {
        let data = serde_json::to_vec(object)?;
        let link = Link {
            offset: self.offset,
            len: data.len() as u64,
            height,
            hash: digest(&data),
        };
        self.out.write_all(&data)?;
        self.offset += link.len;
        Ok(link)
    }

    fn tree<K: Serialize + Clone>(&mut self, mut entries: Vec<(K, Link)>) -> Result<Link> {
        while entries.len() > 1 {
            let mut next = Vec::with_capacity(entries.len().div_ceil(FANOUT));
            for group in entries.chunks(FANOUT) {
                next.push((group[0].0.clone(), self.page(group, group[0].1.height + 1)?));
            }
            entries = next;
        }
        Ok(entries.pop().context("empty tree")?.1)
    }

    fn parity(&mut self, m: &Manifest) -> Result<Option<Parity>> {
        let Some(code) = &m.pq_v1 else {
            return Ok(None);
        };
        self.stripes(code, &protection::ordered(&m.index))
    }

    fn stripes(&mut self, code: &Protection, ordered: &[(&str, u64)]) -> Result<Option<Parity>> {
        let mut entries = vec![];
        for (number, (chunk, pair)) in ordered.chunks(code.width).zip(&code.pairs).enumerate() {
            let mut data = Vec::with_capacity(chunk.len());
            for &(hash, len) in chunk {
                self.membership.insert(hash.to_owned(), number);
                data.push((hash.to_owned(), len));
            }
            let link = self.page(
                &Stripe {
                    number,
                    data,
                    pair: pair.clone(),
                },
                0,
            )?;
            entries.push((number, link));
        }
        let tree = if entries.is_empty() {
            None
        } else {
            Some(self.tree(entries)?)
        };
        Ok(Some(Parity {
            width: code.width,
            tree,
        }))
    }

    fn leaf(&self, chunk: &[Block]) -> Leaf {
        let stripes = if self.membership.is_empty() {
            vec![]
        } else {
            chunk.iter().map(|b| self.membership[&b.hash]).collect()
        };
        Leaf {
            blocks: chunk.to_vec(),
            stripes,
        }
    }
    fn blocks(&mut self, v: &[Block]) -> Result<Link> {
        let mut entries = vec![];
        for chunk in v.chunks(FANOUT) {
            let leaf = self.leaf(chunk);
            entries.push((chunk[0].start, self.page(&leaf, 0)?));
        }
        self.tree(entries)
    }

    fn flush_group(
        &mut self,
        names: &mut Vec<(String, Link)>,
        group: &mut Directory,
    ) -> Result<()> {
        if let Some((first, _)) = group.first_key_value() {
            names.push((first.clone(), self.page(group, 0)?));
            group.clear();
        }
        Ok(())
    }

    fn directory(&mut self, m: &Manifest) -> Result<Option<Link>> {
        self.build_directory(&m.schema, |writer, _, name, _| {
            Ok(match m.index.get(name) {
                None => Parts::Empty,
                Some(Partition::Flat(blocks)) if blocks.len() == 1 => {
                    Parts::Inline(writer.leaf(blocks))
                }
                Some(Partition::Flat(blocks)) => Parts::Flat(writer.blocks(blocks)?),
                Some(Partition::Packed { tiles }) => {
                    let mut regions = Vec::with_capacity(tiles.len());
                    for t in tiles {
                        regions.push(Rectangle {
                            origin: t.origin.clone(),
                            shape: t.shape.clone(),
                            blocks: writer.blocks(&t.blocks)?,
                        });
                    }
                    Parts::Packed(regions)
                }
            })
        })
    }

    fn build_directory(
        &mut self,
        schema: &Schema,
        mut part: impl FnMut(&mut Self, usize, &str, &Spec) -> Result<Parts>,
    ) -> Result<Option<Link>> {
        let mut names = vec![];
        let mut group = Directory::new();
        for (ordinal, (name, spec)) in schema.iter().enumerate() {
            let parts = part(self, ordinal, name, spec)?;
            // Keep large geometry tables out of unrelated scalar lookups.
            let large = matches!(&parts, Parts::Packed(regions) if regions.len() > 8);
            if large && !group.is_empty() {
                self.flush_group(&mut names, &mut group)?;
            }
            group.insert(name.clone(), (spec.clone(), parts));
            if large || group.len() == 16 {
                self.flush_group(&mut names, &mut group)?;
            }
        }
        self.flush_group(&mut names, &mut group)?;
        if names.is_empty() {
            Ok(None)
        } else {
            Ok(Some(self.tree(names)?))
        }
    }
}

pub fn write(dir: &Path, name: &str, m: &Manifest) -> Result<String> {
    publish_manifest(dir, name, m.step, |writer| {
        let parity = writer.parity(m)?;
        let names = writer.directory(m)?;
        Ok((names, parity))
    })
}

// The stripe pages precede the block leaves in SPG1. Collect only
// first occurrences, then replay the pinned receipts to write the leaves.
fn protect(
    dir: &Path,
    s: &Session,
    width: usize,
    mut merge: Merge,
    writer: &mut Writer,
) -> Result<(Option<Parity>, blake3::Hash)> {
    let mut distinct = BTreeMap::new();
    for (ordinal, (key, spec)) in s.schema.iter().enumerate() {
        merge.tensor(ordinal, key, spec, |b| {
            let seq = distinct.len();
            let (len, _) = *distinct.entry(b.hash).or_insert((b.len, seq));
            ensure!(len == b.len, "inconsistent chunk length");
            Ok(())
        })?;
    }
    let digest = merge.finish()?;
    let mut data: Vec<_> = distinct.into_iter().collect();
    data.sort_unstable_by_key(|(_, (len, seq))| (std::cmp::Reverse(*len), *seq));
    let ordered: Vec<_> = data
        .iter()
        .map(|(hash, (len, _))| (hash.as_str(), *len))
        .collect();
    let code = protection::encode_ordered(dir, &ordered, width)?;
    Ok((writer.stripes(&code, &ordered)?, digest))
}

pub fn write_merged(
    dir: &Path,
    name: &str,
    epoch: u64,
    s: &Session,
    mut merge: Merge,
    scrub: bool,
) -> Result<String> {
    let mut scratch = Vec::new();
    publish_manifest(dir, name, s.step, |writer| {
        let (parity, expected) = if let Some(width) = s.stripe_width {
            let (code, digest) = protect(dir, s, width, merge, writer)?;
            fault("protected_replay");
            merge = Merge::open(dir, epoch, s)?.context("receipt format changed")?;
            (code, Some(digest))
        } else {
            (None, None)
        };
        let names = writer.build_directory(&s.schema, |writer, ordinal, key, spec| {
            let mut leaf = Leaf::default();
            let mut links = levels::Level::default();
            merge.tensor(ordinal, key, spec, |b| {
                if parity.is_some() {
                    leaf.stripes.push(
                        *writer
                            .membership
                            .get(&b.hash)
                            .context("missing stripe member")?,
                    );
                } else {
                    crate::check_block(dir, &b, scrub, &mut scratch)?;
                }
                leaf.blocks.push(b);
                if leaf.blocks.len() == FANOUT {
                    links.push(dir, (leaf.blocks[0].start, writer.page(&leaf, 0)?))?;
                    leaf.blocks.clear();
                    leaf.stripes.clear();
                    fault("merged_leaf");
                }
                Ok(())
            })?;
            if spec.bytes()? == 0 {
                return Ok(Parts::Empty);
            }
            if leaf.blocks.len() == 1 && leaf.blocks[0].start == 0 {
                return Ok(Parts::Inline(leaf));
            }
            if !leaf.blocks.is_empty() {
                links.push(dir, (leaf.blocks[0].start, writer.page(&leaf, 0)?))?;
            }
            Ok(Parts::Flat(links.finish(dir, writer)?))
        })?;
        let actual = merge.finish()?;
        ensure!(
            expected.is_none_or(|d| d == actual),
            "receipts changed during protected commit"
        );
        Ok((names, parity))
    })
}

fn publish_manifest(
    dir: &Path,
    name: &str,
    step: Option<u64>,
    build: impl FnOnce(&mut Writer) -> Result<(Option<Link>, Option<Parity>)>,
) -> Result<String> {
    let (tmp, file) = temporary(dir)?;
    let mut w = Writer {
        out: BufWriter::new(file),
        offset: 0,
        membership: BTreeMap::new(),
    };
    let (names, parity) = build(&mut w)?;
    let root = Root {
        version: 1,
        step,
        names,
        parity,
        bytes: w.offset,
    };
    let link = w.page(&root, 0)?;
    w.out.flush()?;
    fault("before_page_footer");
    w.out.write_all(&link.len.to_le_bytes())?;
    w.out.write_all(MAGIC)?;
    w.out.flush()?;
    sync(w.out.get_ref())?;
    fs::hard_link(&tmp, dir.join(name))?;
    fs::remove_file(tmp)?;
    sync(&File::open(dir)?)?;
    Ok(link.hash)
}

// One authenticated branch per level. A sequential scan reuses ancestors
// without retaining the part of the tree that it already consumed.
type Branches<K> = BTreeMap<u8, (Link, Vec<(K, Link)>)>;

pub struct Pager {
    branches: Branches<u64>,
    file: File,
    root: Root,
    pub pages: u64,
    pub bytes: u64,
}

impl Pager {
    pub fn open(path: &Path, expected: &str) -> Result<Self> {
        let file = File::open(path)?;
        let end = file
            .metadata()?
            .len()
            .checked_sub(FOOTER)
            .context("short page footer")?;
        let mut trailer = [0; FOOTER as usize];
        file.read_exact_at(&mut trailer, end)?;
        ensure!(&trailer[8..] == MAGIC, "page footer magic");
        let len = u64::from_le_bytes(trailer[..8].try_into()?);
        // The footer is outside the authenticated tree. Never allocate
        // according to an unchecked length from the end of the file.
        ensure!(len <= 4096 && len <= end, "page footer length");
        let mut raw = vec![0; len as usize];
        file.read_exact_at(&mut raw, end - len)?;
        ensure!(digest(&raw) == expected, "manifest digest mismatch");
        let root: Root = serde_json::from_slice(&raw)?;
        ensure!(
            root.version == 1 && root.bytes == end - len,
            "manifest size or version"
        );
        Ok(Self {
            branches: Branches::new(),
            file,
            root,
            pages: 1,
            bytes: len + FOOTER,
        })
    }

    fn page<T: DeserializeOwned>(&mut self, link: &Link) -> Result<T> {
        ensure!(
            link.offset <= self.root.bytes
                && link.len <= self.root.bytes - link.offset
                && link.height <= 32,
            "invalid page bounds"
        );
        let mut data = vec![0; link.len.try_into()?];
        self.file.read_exact_at(&mut data, link.offset)?;
        ensure!(
            digest(&data) == link.hash,
            "page checksum at {}",
            link.offset
        );
        self.pages += 1;
        self.bytes += link.len;
        Ok(serde_json::from_slice(&data)?)
    }

    fn children<K: Ord + DeserializeOwned>(&mut self, link: &Link) -> Result<Vec<(K, Link)>> {
        let children: Vec<(K, Link)> = self.page(link)?;
        ensure!(
            (1..=FANOUT).contains(&children.len())
                && children.windows(2).all(|w| w[0].0 < w[1].0)
                && children.iter().all(|(_, l)| l.height == link.height - 1
                    && l.offset < link.offset
                    && l.len <= link.offset - l.offset),
            "invalid index branch"
        );
        Ok(children)
    }

    fn seek<K: Ord + DeserializeOwned, T: DeserializeOwned>(
        &mut self,
        mut link: Link,
        key: &K,
        cache: &mut Branches<K>,
    ) -> Result<T> {
        while link.height > 0 {
            if cache.get(&link.height).is_none_or(|(old, _)| old != &link) {
                cache.insert(link.height, (link.clone(), self.children::<K>(&link)?));
            }
            let children = &cache[&link.height].1;
            let i = children
                .partition_point(|(k, _)| k <= key)
                .saturating_sub(1);
            link = children[i].1.clone();
        }
        self.page(&link)
    }

    // Maintenance walks every page, including leaves a local restore skips.
    fn walk<K: Ord + DeserializeOwned, T: DeserializeOwned>(
        &mut self,
        link: &Link,
        visit: &mut impl FnMut(&mut Self, T) -> Result<()>,
    ) -> Result<()> {
        if link.height == 0 {
            let data = self.page(link)?;
            visit(self, data)
        } else {
            for (_, child) in self.children::<K>(link)? {
                self.walk::<K, T>(&child, visit)?;
            }
            Ok(())
        }
    }

    fn all_blocks(&mut self, root: &Link) -> Result<Vec<Block>> {
        let mut out = vec![];
        self.walk::<u64, Leaf>(root, &mut |_, v| {
            out.extend(v.blocks);
            Ok(())
        })?;
        Ok(out)
    }

    pub fn full(mut self) -> Result<Manifest> {
        let mut schema = Schema::new();
        let mut index = Index::new();
        if let Some(root) = self.root.names.clone() {
            self.walk::<String, Directory>(&root, &mut |pager, group| {
                for (name, (spec, parts)) in group {
                    let part = match parts {
                        Parts::Inline(v) => Some(Partition::Flat(v.blocks)),
                        Parts::Empty => None,
                        Parts::Flat(tree) => Some(Partition::Flat(pager.all_blocks(&tree)?)),
                        Parts::Packed(regions) => {
                            let mut tiles = vec![];
                            for r in regions {
                                tiles.push(Tile {
                                    origin: r.origin,
                                    shape: r.shape,
                                    blocks: pager.all_blocks(&r.blocks)?,
                                });
                            }
                            Some(Partition::Packed { tiles })
                        }
                    };
                    if let Some(part) = part {
                        index.insert(name.clone(), part);
                    }
                    ensure!(schema.insert(name, spec).is_none(), "duplicate tensor");
                }
                Ok(())
            })?;
        }
        let pq_v1 = if let Some(code) = self.root.parity.take() {
            protection::valid_width(code.width)?;
            let mut pairs = vec![];
            let ordered = protection::ordered(&index);
            let mut expected = ordered.chunks(code.width);
            if let Some(tree) = code.tree {
                self.walk::<usize, Stripe>(&tree, &mut |_, stripe| {
                    let chunk = expected.next().context("extra recovery stripe")?;
                    ensure!(
                        pairs.len() == stripe.number
                            && stripe
                                .data
                                .iter()
                                .map(|(h, len)| (h.as_str(), *len))
                                .eq(chunk.iter().copied()),
                        "invalid stripe membership"
                    );
                    pairs.push(stripe.pair);
                    Ok(())
                })?;
            }
            ensure!(expected.next().is_none(), "missing recovery stripe");
            Some(Protection {
                width: code.width,
                pairs,
            })
        } else {
            None
        };
        Ok(Manifest {
            schema,
            index,
            step: self.root.step,
            pq_v1,
        })
    }
    pub fn headers(&mut self, views: &[View]) -> Result<(Schema, BTreeMap<String, Parts>)> {
        let mut schema = Schema::new();
        let mut parts = BTreeMap::new();
        let mut cache = Branches::new();
        let mut group = Directory::new();
        for name in views.iter().map(|v| &v.name).collect::<BTreeSet<_>>() {
            if !group.contains_key(name) {
                let root = self.root.names.clone().context("unknown tensor")?;
                group = self.seek(root, name, &mut cache)?;
            }
            let (spec, part) = group.remove(name).context("unknown tensor")?;
            if let Parts::Inline(leaf) = &part {
                ensure!(
                    leaf.blocks.len() == 1
                        && leaf.blocks[0].start == 0
                        && leaf.blocks[0].len == spec.bytes()?
                        && (1..=MAX).contains(&leaf.blocks[0].len)
                        && leaf.stripes.len() == usize::from(self.root.parity.is_some()),
                    "invalid inline block"
                );
            }
            schema.insert(name.clone(), spec);
            parts.insert(name.clone(), part);
        }
        Ok((schema, parts))
    }

    pub fn stripe(&mut self, number: usize) -> Result<Stripe> {
        let root = self
            .root
            .parity
            .as_ref()
            .and_then(|p| p.tree.clone())
            .context("missing parity tree")?;
        let stripe: Stripe = self.seek(root, &number, &mut Branches::new())?;
        ensure!(stripe.number == number, "misdirected stripe");
        Ok(stripe)
    }
    pub fn leaf(&mut self, root: &Link, byte: u64) -> Result<Leaf> {
        let mut cache = std::mem::take(&mut self.branches);
        let leaf: Leaf = self.seek(root.clone(), &byte, &mut cache)?;
        self.branches = cache;
        let blocks = &leaf.blocks;
        ensure!(
            leaf.stripes.len()
                == if self.root.parity.is_some() {
                    blocks.len()
                } else {
                    0
                },
            "invalid stripe table"
        );
        ensure!(
            (1..=FANOUT).contains(&blocks.len())
                && blocks
                    .iter()
                    .all(|b| (1..=MAX).contains(&b.len) && b.start.checked_add(b.len).is_some())
                && blocks
                    .windows(2)
                    .all(|w| w[0].start + w[0].len == w[1].start)
                && blocks[0].start <= byte
                && blocks.last().is_some_and(|b| b.start + b.len > byte),
            "invalid block leaf"
        );
        Ok(leaf)
    }
}
