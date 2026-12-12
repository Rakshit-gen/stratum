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
2. Only the active epoch may publish receipts or commit. Replacement fences the
   entire old cohort. No epoch reuse after pruning. One coordinator wins a race.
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
