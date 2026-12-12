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
