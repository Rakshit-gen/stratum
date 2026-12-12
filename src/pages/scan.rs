//! Verify and mark without constructing the global block index. Protected
//! generations additionally retain one membership record per distinct hash.
use super::*;

#[derive(Default)]
struct Members {
    // length, claimed stripe, first occurrence in manifest order
    data: BTreeMap<String, (u64, usize, usize)>,
}

impl Members {
    fn remember(&mut self, b: &Block, stripe: usize) -> Result<()> {
        let n = self.data.len();
        let (len, group, _) = *self
            .data
            .entry(b.hash.clone())
            .or_insert((b.len, stripe, n));
        ensure!(
            (len, group) == (b.len, stripe),
            "inconsistent stripe membership"
        );
        Ok(())
    }

    fn verify(
        self,
        pager: &mut Pager,
        code: Parity,
        mut visit: impl FnMut(&str, &str, u64) -> Result<()>,
    ) -> Result<()> {
        protection::valid_width(code.width)?;
        let mut ordered: Vec<_> = self.data.into_iter().collect();
        ordered.sort_unstable_by_key(|(_, (len, _, seq))| (std::cmp::Reverse(*len), *seq));
        let mut groups = ordered.chunks(code.width).enumerate();
        if let Some(tree) = code.tree {
            pager.walk::<usize, Stripe>(&tree, &mut |_, stripe| {
                let (i, expected) = groups.next().context("extra stripe")?;
                ensure!(
                    i == stripe.number && expected.len() == stripe.data.len(),
                    "invalid stripe"
                );
                for ((name, (len, id, _)), (hash, size)) in expected.iter().zip(&stripe.data) {
                    ensure!(
                        *id == i && name == hash && len == size,
                        "invalid stripe membership"
                    );
                    // Each digest occurs in exactly one stripe. Verify the
                    // payload once even when thousands of leaves share it.
                    visit(name, hash, *len)?;
                }
                let size = stripe.data[0].1;
                for (prefix, hash) in protection::PREFIXES.into_iter().zip(stripe.pair) {
                    let name = format!("{prefix}{hash}");
                    ensure!(protection::is_parity(&name), "invalid parity digest");
                    visit(&name, &hash, size)?;
                }
                Ok(())
            })?;
        }
        ensure!(groups.next().is_none(), "missing stripe");
        Ok(())
    }
}

impl Pager {
    pub fn scan(self, visit: impl FnMut(&str, &str, u64) -> Result<()>) -> Result<Option<u64>> {
        self.traverse(visit, |_, _| {})
    }

    pub fn schema(self) -> Result<Schema> {
        let mut schema = Schema::new();
        self.traverse(
            |_, _, _| Ok(()),
            |name, spec| {
                schema.insert(name.to_owned(), spec);
            },
        )?;
        Ok(schema)
    }

    fn traverse(
        mut self,
        mut visit: impl FnMut(&str, &str, u64) -> Result<()>,
        mut tensor: impl FnMut(&str, Spec),
    ) -> Result<Option<u64>> {
        let mut members = Members::default();
        let protected = self.root.parity.is_some();
        let mut prev = None;
        if let Some(root) = self.root.names.take() {
            self.walk::<String, Directory>(&root, &mut |pager, group| {
                for (name, (spec, part)) in group {
                    ensure!(
                        prev.as_ref().is_none_or(|p| p < &name),
                        "unsorted tensor directory"
                    );
                    let width = spec.width()?;
                    let mut consume = |leaf: Leaf, mut next: u64| -> Result<u64> {
                        ensure!(
                            (1..=FANOUT).contains(&leaf.blocks.len())
                                && leaf.stripes.len()
                                    == if protected { leaf.blocks.len() } else { 0 },
                            "invalid leaf"
                        );
                        for (i, b) in leaf.blocks.iter().enumerate() {
                            next = b.advance(&name, next, width)?;
                            ensure!(
                                b.hash.len() == 64
                                    && b.hash.bytes().all(|byte| byte.is_ascii_hexdigit()),
                                "invalid digest"
                            );
                            if protected {
                                members.remember(b, leaf.stripes[i])?;
                            } else {
                                visit(&b.hash, &b.hash, b.len)?;
                            }
                        }
                        Ok(next)
                    };
                    let mut scan = |tree: &Link, bytes: u64| -> Result<()> {
                        let mut next = 0;
                        pager.walk::<u64, Leaf>(tree, &mut |_, leaf| {
                            next = consume(leaf, next)?;
                            Ok(())
                        })?;
                        ensure!(next == bytes, "incomplete {name}");
                        Ok(())
                    };
                    match part {
                        Parts::Empty => ensure!(spec.bytes()? == 0, "missing tensor"),
                        Parts::Inline(leaf) => ensure!(
                            leaf.blocks.len() == 1 && consume(leaf, 0)? == spec.bytes()?,
                            "bad inline tensor"
                        ),
                        Parts::Flat(tree) => scan(&tree, spec.bytes()?)?,
                        Parts::Packed(tiles) => tiles_cover(
                            &name,
                            &spec,
                            &tiles,
                            |t| (&t.origin, &t.shape),
                            |t, n| scan(&t.blocks, n),
                        )?,
                    }
                    tensor(&name, spec);
                    prev = Some(name);
                }
                Ok(())
            })?;
        }
        if let Some(code) = self.root.parity.take() {
            members.verify(&mut self, code, visit)?;
        }
        Ok(self.root.step)
    }
}
