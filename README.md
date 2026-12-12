# Stratum

Stratum checkpoints named CPU tensor ranges on a shared filesystem. A worker
can save the middle of an Adam moment and later restore a different slice of
it. The only things that have to survive a change in world size are the logical
name, dtype, shape and element order.

The storage engine, planner and bounded snapshot queue are in Rust. Python
passes tensor addresses and small JSON descriptors through ctypes. Tensor
payloads never go through JSON or pickle.

[Layout and commit protocol](docs/design.md) · [Recovery guide](docs/recovery.md) · [Benchmarks](docs/measurements.md)

## Run locally

Use recent stable Rust, Python and a PyTorch build with Gloo. The recorded
environment used Rust 1.100 and Python 3.14 on Apple silicon.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
make test
make bench
make bench-reshard
make bench-window
make bench-pages
make bench-coordinator
STRATUM_BENCH_PROTECTED=1 make bench-coordinator
make bench-recovery
# Optional, with a nightly Rust toolchain
cargo install cargo-fuzz --locked --root target/fuzz-tools
make fuzz
```

For an existing Python environment use `make test PYTHON=python3`.
To use the binding separately, run `make build` and set `PYTHONPATH=python`.
The failure suite needs a special build that can terminate the process.
The test target rebuilds the normal library before training.

## One tensor, two writers, three readers

Create a dedicated empty directory on durable storage. Every process opens
the same directory. The example assumes a Gloo process group and a contiguous
local tensor. Only rank zero calls begin. Broadcast the returned epoch, since
a delayed worker that guesses the latest epoch could write into the wrong job.

```python
import torch
import torch.distributed as dist
from stratum import Store

store = Store("/checkpoints/run-47")
rank, world = dist.get_rank(), dist.get_world_size()
schema = {"layer.weight": {"shape": [23], "dtype": "float32"}}
step = 120  # read this from the local training loop on each rank
token = [store.begin(world, schema, step=step) if rank == 0 else None]
dist.broadcast_object_list(token, src=0)
epoch = token[0]
lo, hi = rank * 23 // world, (rank + 1) * 23 // world
weight = torch.arange(lo, hi, dtype=torch.float32)
job = store.snapshot(epoch, rank, [("layer.weight", lo, weight)], step=step)
# Read-only computation may overlap the copies.
job.staged.result()    # safe to mutate the source
job.prepared.result()  # rank receipt is durable
dist.barrier()
if rank == 0:
    store.commit(epoch)
dist.barrier()
```

The training step is optional. When set, each worker must supply the same
value, including ranks with empty shards and replacement workers. The engine
checks the reported number. It cannot infer the step from weight values.

In the new group, use the committed epoch and recompute the bounds.

```python
rank, world = dist.get_rank(), dist.get_world_size()
lo, hi = rank * 23 // world, (rank + 1) * 23 // world
weight = torch.empty(hi - lo)
store.restore(epoch, [("layer.weight", lo, weight)])
```

Every new commit records its manifest digest in the catalog. A swapped
manifest fails verification even when its own checksum is valid. For a
coordinated restart, rank zero can call `store.select()` and broadcast one
epoch and digest. See [choosing a restart point](docs/recovery.md#choosing-a-restart-point)
for the rollback policy and `expected_root` check.

## Reading a small slice of a large checkpoint

Stratum switches to a paged manifest at 128 tensor names or 256 block
references. These are heuristics. Set `paged=True` or `paged=False` on
`store.begin` to force either format. Existing JSON checkpoints remain
readable, and replicas carry the source format and root digest.

A worker restoring one range looks up the name, then walks only the block
pages covering its intersections. If a chunk is missing, a third tree locates
the parity group. The catalog authenticates the root and every visited page
is checked before use. `restore` returns `manifest_pages` and `manifest_bytes`
for paged reads, separately from verified payload bytes. Run `make bench-pages`
to compare sparse and complete reads of identical data in both formats.

A successful slice read can coexist with damage elsewhere in the file.
Use `verify` for a complete check. The [format notes](docs/design.md#spg1-file-layout)
explain the on-disk layout and memory costs.

## Switching the partition axis

An integer offset counts elements in flattened global order. A tuple gives the
origin of a rectangular shard. Its extents come from the local tensor shape.
For example, take an 11 by 23 parameter. Two writers own columns 0 through 10
and 11 through 22. On restart, rank 1 of three needs rows 3
through 6 from both writers.

```python
# Each writer has its own contiguous weight and moments, shaped [11, 11]
# or [11, 12]. The coordinator declared [11, 23] for each name.
origin = (0, 0 if rank == 0 else 11)
parts = [(name, origin, tensor) for name, tensor in local_state.items()]
job = store.snapshot(epoch, rank, parts)
job.prepared.result()
# Coordinate commit as above. In the new three-rank group, rank 1 can do
weight = torch.empty(4, 23)
stats = store.restore(epoch, [("layer.weight", (3, 0), weight)])
```

The planner intersects packed rows in global order. A chunk may cross many
rows. The reader keeps its verified bytes while scattering adjacent runs and
returns the number of reads, copies, verified bytes and useful bytes. The last
two numbers reveal how much extra data a narrow request costs.

A tensor can be saved flat and read as rectangles, or vice versa. Within one
save, pick a single convention per tensor. A replicated scalar has shape
`[]`. Save it on one rank and read it wherever needed. Empty ranks still
prepare. [The Gloo test](tests/training.py) switches axes for the weights
and both Adam moments, then checks the remaining optimizer updates.

## Replacing one worker

After a coordinator restart, inspect `status()` for the committed epoch first.
For an active epoch, `progress(epoch)` checks receipt metadata. Add
`scrub=True` to read all prepared chunks and identify damaged ranks. Rank keys
in the attempts and damaged maps are strings. Attempt zero is implicit.

```python
report = store.progress(epoch, scrub=True)
# The coordinator has determined that rank 1 needs a replacement.
expected = report["attempts"].get("1", 0)
token = store.replace(epoch, rank=1, expected=expected)
# Send this token to the replacement along with the epoch.
store.snapshot(epoch, 1, recovered_parts, attempt=token, step=step).prepared.result()
# Once all ranks have prepared, optionally verify payloads before publication.
store.commit(epoch, scrub=True)
```

The old rank loses its right to prepare. Other ranks keep their receipts.
A competing replacement with the old attempt fails. A crash during replacement
leaves either the prior attempt or its successor visible. Recheck progress
before sending work. A replacement must reproduce the same step. If it cannot,
abort the epoch and start over.

If a chunk is damaged, fence every affected rank and run `gc()` before retrying.
A retained checkpoint may still pin the bad object. In that case GC preserves
it and a deduplication hit fails verification. Repair the retained epoch if protected, or recover
from a good copy before reusing the store. A scrub reports corruption and never silently overwrites it.

## Recovering lost chunks

A protected epoch tolerates two missing or corrupt files per stripe. Choose
the width when declaring the schema. The rest of the save protocol stays the
same.

```python
epoch = store.begin(world, schema, stripe_width=8)  # coordinator only
```

Protection is optional. Eight full chunks plus two parity chunks cost 25%
extra payload space. The coordinator reads the data again during commit.
A healthy restore reads only the required data chunks. A damaged read can
recover in memory. Use `store.audit(epoch)` to see damage and
`store.repair(epoch)` to persist verified reconstructions.

For a separate copy, call `store.replicate(epoch, backup_directory)`. The
destination keeps its own epoch numbers. The returned dictionary includes
the destination epoch and the bytes copied or reused. Both stores must be on
mounted filesystems with the required locking and sync behavior.

If three members of one stripe are lost, or a manifest itself is damaged,
use `store.repair_from(epoch, backup_directory)`. The local catalog must
survive. The engine finds the matching digest in the backup, replaces
damaged objects and verifies the local checkpoint. A matching training
step alone is insufficient. See [peer repair](docs/recovery.md#repair-from-a-peer).

The [Gloo test](tests/training.py) copies a protected checkpoint, retires
the original, deletes two data files from the copy and resumes on a different
number of workers before repairing the files. The [recovery guide](docs/recovery.md)
covers the Rust CLI, retry behavior and failure boundaries.

## What happens on disk

- The coordinator declares the complete schema. Starting a new epoch cancels
  the previous uncommitted cohort. Use replace to retry a single rank.
- Each rank copies and hashes blocks, normally 4 MiB apiece. A single-slot
  channel feeds a disk thread. At most three payload blocks are in flight per
  snapshot, plus one scratch block when checking a deduplication hit. A slow
  disk can stall staging. Each Python process runs one snapshot at a time.
- New blocks are synced and hard-linked under their BLAKE3 digest. A rank
  syncs the directory before publishing its checksummed receipt. The coordinator
  checks all receipts, exact coverage and file lengths, then syncs a manifest
  and atomically replaces the catalog. The default commit checks lengths and trusts
  hashes calculated at prepare. Call `verify(epoch)` to scrub a retained epoch.
- Restore binary-searches each requested start, verifies each intersecting
  block and copies the overlap straight into the destination. Healthy reads use one scratch block. A degraded read also
  needs the two syndrome buffers. A late error can leave earlier ranges filled. Discard the
  destinations and retry from a good generation.
- `status()` reports retained epochs and the current session. After a coordinator
  exit, check retained epochs first. Retry commit if still active and all ranks
  prepared, or call `abort(epoch)`. An abandoned session pins its receipts.
  `drop(epoch)` removes visibility. `gc()` reclaims unreferenced files including
  interrupted writes. Collection never repairs corruption.

## Boundaries

Use a trusted, dedicated POSIX directory with coherent directory locks, hard
links, atomic rename, file and directory fsync. Keep the directory and catalog
in place. Durably create the directory in its parent before use. The lock is
shared for prepare and restore, exclusive for catalog changes and GC. A slow
reader delays retirement. A hung writer can delay fencing. Training processes
handle membership, broadcast and timeouts. There is one active epoch per store.

Only dense contiguous native-endian CPU storage is supported. Keep storage
alive and unchanged through staging, including aliases and buffers updated in
forward. The binding checks tensor addresses, sizes and available PyTorch
version counters before and after copying. Inference tensors lack a version
counter. Raw writes and some aliases can bypass it. Never race a write with
a copy or reenter the store from a staging callback.

Keep restore destinations exclusive, disjoint and outside any active
autograd graph. The C ABI trusts local pointers. Never feed it external JSON.
The binding handles tensors only. Save application counters, RNG state and
sampler positions explicitly when needed. No automatic FSDP layout conversion.

Use the same engine version across processes. Existing flat manifests remain
readable. Older writers can discard catalog digests during updates. Finish
upgrading every process before writing to a store with the new format.

For paged commits of flat shards, the coordinator merges sorted
rank receipts 64 records at a time per rank. A large index spills links to
temporary storage. Workers still sort local block metadata in memory.
P/Q takes two passes and tracks distinct payloads. Paged inspection,
replication, verification and GC walk the pages. Replication and GC track
distinct files. Rectangular commits, legacy receipts, JSON manifests, audit
and local parity repair still use the full index. See the
[protected checkpoint measurements](docs/measurements.md#protected-checkpoints).

Paged readers load the
geometry of requested tensors and keep a bounded path through block metadata.
Repeated views can reread blocks. Shifting shard boundaries can reduce deduplication.
The flat directory and exclusive metadata phase have only been tested locally.
No GPU, network filesystem or power-cut results are implied.
