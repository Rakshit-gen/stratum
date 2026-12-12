# Design record

## What carries over

[PyTorch's planner](https://github.com/pytorch/pytorch/blob/main/torch/distributed/checkpoint/planner_helpers.py)
intersects the requested and stored shards and computes offsets on each side.
Its [filesystem writer](https://github.com/pytorch/pytorch/blob/main/torch/distributed/checkpoint/filesystem.py)
flushes rank files before publishing metadata by rename. I want the same separation
between local data and global visibility, with explicit directory sync and an
unambiguous answer when a coordinator dies after rename.

[DeepSpeed's converter](https://github.com/deepspeedai/DeepSpeed/blob/master/deepspeed/checkpoint/ds_to_universal.py)
has to distinguish row partitions, replicated weights and fused parameters whose
subcomponents were split separately. Concatenating by rank can silently reorder
a fused projection. Require the caller to describe canonical row-major element
ranges, with separate names for moments and counters. Split fused layouts into
runs at the adapter boundary. This avoids both a consolidation pass and guessing
semantics from names.

[DataStates-LLM](https://arxiv.org/abs/2406.10707) exploits the gap between
optimizer writes. [DCP staging](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html)
also separates safe mutation from upload. A second full host copy defeats the
memory goal. Pipeline copies through a bounded queue and let slow storage delay
the mutation fence. A forward pass that updates running statistics violates the
immutable window for those buffers. Freeze them separately or wait first.

## Invariants before code

1. A generation declares its tensor inventory and worker count up front. Every
   rank prepares exactly once, even if empty. Sorted runs cover each tensor
   exactly once. Bytes equal element count times dtype width.
2. Only the active epoch may publish receipts or commit. A new epoch fences the
   entire old cohort. A rank replacement fences only its old attempt. No epoch reuse after pruning. One coordinator wins a race.
3. A published catalog references only synced, checksummed manifests and chunks.
   Rename is the visibility point. Sync the containing directory before success.
   After uncertain completion inspect the catalog. A partial prepare is invisible.
4. GC holds an exclusive filesystem lock through marking and deletion. Prepared
   receipts and retained manifests are roots. Writers and readers hold shared
   locks across payload I/O. A failed mark must prevent sweeping.
5. Check each whole touched chunk before copying its intersection. Never assemble
   a global tensor. Discard destinations on error. Staging owns bounded payload
   memory independent of model size. Metadata scales with the number of runs.
6. Caller keeps source storage stable until staged and destinations exclusive
   until return. Only a successful global commit permits advertising a checkpoint.

## Build order

- Implement checked interval arithmetic and compare to a dense oracle.
- Implement immutable objects, rank receipts, catalog publication, restore and GC.
- Bind contiguous CPU tensor views. Exercise process death at persistence boundaries.
- Resume sharded Adam across process counts. Compare durable save and restore
  with DCP using the same tensors, rank layout and filesystem.

## Packed shards and rank recovery

A 4096 by 4096 weight split by columns used to require 4096 independent runs
per rank. The writer synced each one. The new unit of storage is a contiguous
local rectangle, chunked across row boundaries. Its origin and extents map
packed offsets back to the global tensor. Keep the existing flat encoding for
ZeRO-style partitions and old checkpoints.

Additional invariants before implementation

1. A saved tensor uses one partition convention. Rectangles stay inside the
   declared shape, have pairwise disjoint interiors and sum to its volume.
   These conditions prove exact coverage without a bitmap. Packed chunks
   separately cover each rectangle in local byte order.
2. Read and write conventions are independent. Intersect sorted global runs
   while retaining both local offsets. Generate runs on demand, skipping
   complete trailing dimensions. No per-row on-disk or in-memory index.
3. Validate the entire destination list before copying. Aliasing between
   writable views is an error. Report useful bytes, verified bytes and reads.
4. Replacing one rank increments its attempt under the catalog lock. Compare
   the expected attempt to prevent competing replacements. Receipts include
   the attempt in the filename. Commit, recovery and GC must agree on the
   current filename even across a crash. Never reuse an attempt in the epoch.
5. A replacement must reconstruct the same training step as the original
   cohort. Storage can enforce membership and layout, not training semantics.

### Cost of a rectangle

A layout stores the first global byte, a contiguous run length and one stride
for each remaining nontrivial dimension. Binary search locates the first
possible overlapping run. Two cursors advance in global order, converting
overlaps back to packed offsets. Each source interval uses the original
chunk-range planner. Only the most recently verified object is cached.

Validation sorts tiles along the axis with the most distinct origins and
checks remaining candidate pairs. It can still take quadratic time for many
tiles with overlapping projections. Restore scans tile descriptors for each
requested view. A spatial index would be worth considering if metadata
profiling shows that this scan dominates. Keeping the flat representation
also preserves binary search for a single slice of a fully flattened model.

The catalog stores only nonzero rank attempts. Attempt zero uses the original
receipt filename. Replacing a worker changes one catalog entry and leaves the
old receipt for GC. Rewriting the receipt in place would make the same
filename mean two different things after an uncertain coordinator exit.

## Two missing objects per stripe

A checksum can reject a bad shard, but it cannot tell a restarted job how
to replace it. The next step is optional P and Q redundancy at commit. This
uses the same directory and survives individual file loss. A failed volume
still requires a separate backup.

Invariants before implementation

1. Each distinct data digest occupies exactly one position in an epoch.
   Repeated tensors cannot turn one missing file into several erasures in
   one stripe. P, Q and data use separate filenames even for identical bytes.
2. An epoch declares its stripe width before prepare. A protected commit
   verifies each input, syncs both parity objects and their directory, then
   publishes the manifest through the existing catalog transaction.
3. Every pair of columns in the parity check matrix must be independent.
   Short chunks are zero extended. Decode truncates to the original length
   and checks the original digest before exposing or replacing bytes.
4. Ordinary restore can reconstruct a missing object without writing. Verify
   still reports missing protection. Repair takes the exclusive lock, checks
   every stripe before modifying files and publishes one verified object
   at a time. Repeating an interrupted repair must converge.
5. GC follows parity references from every retained manifest. Parity created
   before an interrupted commit may be swept and regenerated from receipts.
6. Encoding and recovery stream the stripe through two accumulators and a
   scratch block. Memory for payloads must not grow with the stripe width.

## Replication boundary

Parity cannot recover the directory itself. A second, independently hosted
store should be able to restore without consulting its source. Replicate a
single committed generation at a time. Pin the source under its read lock,
try the destination write lock without waiting, and reject an active training
epoch at the destination. This avoids a cycle for opposing copies.

The destination owns its epoch numbers. Copy and verify unique objects, sync
their directory, install the manifest and record its canonical fingerprint
and destination epoch in one catalog update. The fingerprint identifies a
retry after an uncertain commit. Interrupted copies leave reusable objects
that GC is free to remove. Never hard-link across stores, even on one disk.

### Encoding details

The two rows of the check matrix use data columns (1, i+1) for zero-based
position i, then (1, 0) for P and (0, 1) for Q. Arithmetic uses GF(256)
with reduction polynomial 0x11d. Distinct nonzero coefficients make every
pair of columns independent. XORing the contributions of the verified
members leaves two syndromes. Invert the missing two columns to recover the
absent bytes. For a single loss the second unknown is known to be zero.
The decoder uses small per-coefficient multiplication tables. A reader keeps
a second recovered data chunk for a later request in the same restore.

Membership is deterministic. Traverse the sorted tensor index and each
partition in manifest order. Keep the first occurrence of each digest,
stable-sort by decreasing length and divide into consecutive groups. This
reduces padding. Updating a digest can change group membership when it
changes deduplication or length. The pq_v1 manifest stores the width and
two digests per group. Changing the grouping rule requires a new format.
A degraded read currently rebuilds the membership table from the index.
This costs metadata time for each independent recovery.

## Binding metadata to its owner

A checksum answers whether a file is intact. In a two-epoch test, copying
manifest-1 over manifest-2 let verify(2) succeed and returned the weights
from step 1. A similar mistake with an old rank receipt can cover the right
range with the wrong payload. The checks below are required before switching
the on-disk writer.

1. New catalog entries pin the BLAKE3 digest of the exact manifest body
   written before publication. Check this binding during every open, including
   marking for GC, copying a replica and verifying a restore.
2. New receipts carry a random session identifier plus epoch, rank and
   attempt. Progress, commit and GC use the same identity check. When the
   coordinator declares a training step, all workers must independently
   report the same step, even when a rank owns no ranges.
3. Keep old receipts readable only for sessions created by old writers.
   Existing generations with no external digest cannot gain a trusted
   identity retroactively. Expose their status to the reader.
4. A queued PyTorch snapshot that observes a changed tensor before copying
   or at the mutation fence must fail before publishing its rank receipt.
   Version counters are a diagnostic. The caller still owns synchronization.

The catalog is the trust boundary. A checksum stored beside a manifest
cannot establish which epoch it belongs to. A digest in a separate atomic
catalog update can. Commit and replication serialize the same Rust type so
an absent optional field cannot change the digest during a copy. Replicas
can have different epoch numbers and still identify the same manifest.

Each new session draws 128 random bits from the OS. This distinguishes
receipts from two unrelated directories with identical numeric counters.
The identifier is public. These checks cover accidental substitution
and stale files. They cannot detect replay of a whole directory or replacement
of the catalog together with its contents. For that case the launcher needs
a previously trusted manifest digest outside the store.
