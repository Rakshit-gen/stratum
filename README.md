# Stratum

Stratum checkpoints named CPU tensor ranges on a shared filesystem. A worker
can save the middle of an Adam moment and later restore a different slice of
it. The only things that have to survive a change in world size are the logical
name, dtype, shape and element order.

The storage engine, planner and bounded snapshot queue are in Rust. Python
passes tensor addresses and small JSON descriptors through ctypes. Tensor
payloads never go through JSON or pickle.

## Run locally

Use recent stable Rust, Python and a PyTorch build with Gloo. The recorded
environment used Rust 1.100 and Python 3.14 on Apple silicon.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
make test
make bench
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
token = [store.begin(world, schema) if rank == 0 else None]
dist.broadcast_object_list(token, src=0)
epoch = token[0]
lo, hi = rank * 23 // world, (rank + 1) * 23 // world
weight = torch.arange(lo, hi, dtype=torch.float32)
job = store.snapshot(epoch, rank, [("layer.weight", lo, weight)])
# Read-only computation may overlap the copies.
job.staged.result()    # safe to mutate the source
job.prepared.result()  # rank receipt is durable
dist.barrier()
if rank == 0:
    store.commit(epoch)
dist.barrier()
```

In the new group, use the committed epoch and recompute the bounds.

```python
rank, world = dist.get_rank(), dist.get_world_size()
lo, hi = rank * 23 // world, (rank + 1) * 23 // world
weight = torch.empty(hi - lo)
store.restore(epoch, [("layer.weight", lo, weight)])
```

Offsets count elements in the flattened global tensor. For a column partition,
pass one contiguous run per row. A replicated scalar has shape `[]`. Save it
on one rank and request it wherever needed. Empty ranks still prepare.
See [training.py](tests/training.py) for a complete sharded Adam example.

## What happens on disk

- The coordinator declares the complete schema. Starting a new epoch cancels
  the previous uncommitted cohort. Use a fresh epoch after replacing a worker.
- Each rank copies and hashes blocks, normally 4 MiB apiece. A single-slot
  channel feeds a disk thread. At most three payload blocks are in flight per
  snapshot, plus one scratch block when checking a deduplication hit. A slow
  disk can stall staging. Each Python process runs one snapshot at a time.
- New blocks are synced and hard-linked under their BLAKE3 digest. A rank
  syncs the directory before publishing its checksummed receipt. The coordinator
  checks all receipts, exact coverage and file lengths, then syncs a manifest
  and atomically replaces the catalog. Commit trusts the hashes calculated at
  prepare. Call `verify(epoch)` for a full scrub.
- Restore binary-searches each requested start, verifies each intersecting
  block and copies the overlap straight into the destination. Payload scratch
  is one block. A late error can leave earlier ranges filled. Discard the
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
forward. Keep restore destinations exclusive, disjoint and outside any active
autograd graph. The C ABI trusts local pointers. Never feed it external JSON.
The binding handles tensors only. Save application counters, RNG state and
sampler positions explicitly when needed. No automatic FSDP layout conversion.

Every reader loads the global metadata index. Tiny runs inflate it, repeated
views can reread a block, and shifting shard boundaries can reduce deduplication.
The flat directory and exclusive metadata phase have only been tested locally.
No GPU, network filesystem or power-cut results are implied.

[Design and sources](docs/design.md) · [Measurements](docs/measurements.md)
