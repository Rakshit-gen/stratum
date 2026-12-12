# Local measurements

Apple M4, macOS 27.2.1, Python 3.14.7, PyTorch 2.15.0. Release Rust build
with fault hooks disabled. Two Gloo processes, one PyTorch CPU thread each.

## Durable publication and warm restore

| Workload | Engine | Median save | Median restore |
| --- | --- | ---: | ---: |
| [Flat](../bench/apple-m4-flat.json) | Stratum | 29.72 ms | 27.34 ms |
| Flat | PyTorch DCP | 30.80 ms | 16.02 ms |
| [Columns to rows](../bench/apple-m4-reshard.json) | Stratum | 29.83 ms | 29.83 ms |
| Columns to rows | PyTorch DCP | 23.89 ms | 18.20 ms |

Run `make bench` and `make bench-reshard`. Raw samples are pairs of save and
restore times in milliseconds. Each command uses one warmup and five measured
iterations, alternating engine order. Take the slower rank for each phase,
then the median. The [first flat run](../bench/apple-m4.json) predates packed
shards and remains available for comparison.

Each rank owns 24 MiB of FP32 data split evenly across a weight and two
moments. Both engines see identical seeded values. The flat test keeps equal
contiguous partitions. The second test saves three 2048 by 2048 matrices by
columns and restores by rows. DCP uses DTensor with Shard(1) then Shard(0).
Stratum uses rectangular origins and 4 MiB chunks. A separate Gloo all-to-all
exchanges reference slices after the timer stops and checks every value.

The directory is fresh and synced before timing. Tensor allocation and
layout setup are outside the timer. Both paths wait for synced data, atomic
metadata publication, directory fsync and a final barrier. The DCP writer
uses sync_files and adds directory fsync before and after finish. A reported
fsync fallback fails the run. Stratum includes begin, staging, receipts and
default commit. An optional precommit payload scrub costs an extra read and
was disabled. Both use ordinary fsync. This measures elapsed time through
publication. It says nothing about training stall with overlapping compute.

DCP restored faster on both layouts and saved faster on the matrix run.
For the matrix restore, Stratum's first rank copied 6,144 row segments from
six verified chunks. Chunk boundaries happened to align with the new row
split. The reader verified exactly 24 MiB to return 24 MiB. Hashing, scratch
copies and planning all contribute to the read path. The timing doesn't
separate their costs. Five warm trials on a laptop give a local baseline.

## Rerun with manifest and staging checks

[The 48 MiB column-to-row rerun](../bench/apple-m4-bound-reshard.json) used
the same local setup and input generation as the first matrix test. Median
save and restore were 30.16 and 31.70 ms for Stratum and 22.45 and 17.93 ms
for DCP. This exercises the ordinary save and restore paths. It excludes
the optional selection scan. The timings from separate runs do
not isolate the cost of the additional checks.

## Paged versus single-document manifests

`make bench-pages` compares two Stratum epochs sharing the same payload
objects. One forces the original JSON manifest and one forces SPG1. This
is a metadata experiment separate from the DCP comparison. Each pair of
restores alternates order. One warmup precedes 11 timed pairs. The single
CPU process checks every output after timing. [Raw samples and byte counts](../bench/apple-m4-pages.json)
include complete reads and reads of the final eight bytes.

| Workload | JSON tail | SPG1 tail | JSON full | SPG1 full |
| --- | ---: | ---: | ---: | ---: |
| 8,192 references to one 16-byte chunk | 4.848 ms | 0.163 ms | 4.942 ms | 3.228 ms |
| 256 unique 64 KiB chunks | 0.316 ms | 0.183 ms | 24.201 ms | 24.150 ms |
| 1,024 named 64-byte tensors | 1.589 ms | 0.140 ms | 37.897 ms | 38.266 ms |

The first case magnifies the cost of the index. It represents only 128 KiB
of logical data. A tail read consumed 8,474 bytes of the 847,888-byte paged
manifest. The JSON reader consumed all 812,398 bytes. The counts describe
manifest bytes requested by the reader, excluding the catalog and filesystem
readahead. The operating system cache was warm.

For 16 MiB of unique data the full-read medians differed by just 0.05 ms.
For 1,024 names, paging reduced the tail lookup to 7,009 metadata bytes
while the complete paged file occupied 173,322 bytes against 149,603 bytes
for JSON. The full read was slightly slower with paging. A page tree costs
extra space and is most useful when a rank reads a small part of the index.

## A deliberately awkward read

The original `make bench-window` run saved a 1 GiB logical tensor built from two alternating
4 MiB CPU buffers. Every logical byte goes through the snapshot queue.
Deduplication left 8 MiB of unique payload and a 27,767 byte JSON manifest.
The default format for this fixture is now paged.
An 8 KiB request straddling the middle boundary verified 8 MiB, a 1024-fold
read amplification. Saving large chunks reduces file count but can make
small reads expensive.

[Process high-water RSS](../bench/apple-m4-window.json) went from 225,280,000
to 242,827,264 bytes across save, commit and restore. The difference includes
allocator and runtime effects. The input intentionally repeats and doesn't
represent a dense 1 GiB training allocation. This is a bounded staging and
deduplication exercise. Real model compression depends on repeated content.

## Cost of two-erasure recovery

`make bench-recovery` runs a separate one-process CPU experiment. It saves
32 MiB of seeded data in 1 MiB chunks. Each paired trial uses the same tensor
in fresh directories. The protected run stores four groups of eight data
chunks plus two parity objects per group, adding 8 MiB. The first two
payloads of the same stripe are then deleted.

| Operation | Plain | Protected |
| --- | ---: | ---: |
| Durable save | 32.66 ms | 98.07 ms |
| Healthy warm restore | 33.37 ms | 33.33 ms |
| Warm restore with two files missing | unavailable | 46.69 ms |
| Persist both repairs | unavailable | 56.15 ms |

[Raw samples](../bench/apple-m4-recovery.json) include five measured pairs
after one warmup. The order alternates. Save includes begin, staging, writes
and commit. Encoding rereads all 32 MiB under the coordinator lock. Healthy
restore skips parity. Degraded restore performed 38 verified object reads,
30 for surviving data plus eight to solve the missing pair. The decoder kept
the second recovered chunk for the next request. Repair includes a full audit,
a second pass over the damaged stripe and two durable replacements. Output
comparisons and the final audit are outside the timers.

These are warm local timings. The parity path took about three times as long
to save. The test did not include a failed disk or a remote backup target.

## Coordinator memory

One 16-byte object appears at every offset of a uint8 tensor. This isolates
the cost of tracking ranges. Four logical ranks prepare receipts sequentially.
Each trial starts with fresh hard links to the same prepared files. Commit
uses the normal length checks and durable publication. GC preview scans the
committed state without deleting files. Both operations run in separate
fresh Python processes without PyTorch. Preparation and full verification
are outside both timers.

| References | Writer | Commit ms | Peak MiB | GC preview ms | Peak MiB |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4,096 | 9c3d332 | 25.11 | 24.75 | 3.23 | 24.39 |
| 4,096 | Streaming | 26.96 | 24.17 | 2.37 | 24.08 |
| 65,536 | 9c3d332 | 366.79 | 38.50 | 45.81 | 31.98 |
| 65,536 | Streaming | 396.79 | 24.33 | 31.82 | 24.11 |

Medians of three runs per cell on the same M4. Peak RSS includes the
interpreter. At 65,536 ranges commit took about 30 ms longer and used
14.2 MiB less peak memory. Rank receipts shrank from 6,550,518 to 3,146,052
bytes. Both sizes produced matching SPG1 digests across writers. GC still
needs a set of live filenames. This workload has just one live data file
and says little about GC on millions of distinct objects or storage bandwidth.

Run `make bench-coordinator`. To repeat the baseline, copy
[`bench/coordinator.py`](../bench/coordinator.py) into a separate checkout
of `9c3d332`, build there with `make build` and run
`PYTHONPATH=python python bench/coordinator.py` with the same environment.
Raw samples are [baseline](../bench/apple-m4-coordinator-9c3d332.json)
and [streaming](../bench/apple-m4-coordinator-stream.json). Each pair gives
elapsed milliseconds and peak RSS in bytes.

## Protected checkpoints

Run `STRATUM_BENCH_PROTECTED=1 make bench-coordinator`. This variant uses
four logical ranks, width-eight P/Q and 256 distinct 16-byte chunks repeated
in the same order. Each operation runs in a separate process. Each trial
copies to an empty local directory. Both stores pass verification outside
the timers as well. The source roots match across builds for both sizes.
For the baseline, use the same script and environment with the release
library and Python module built from `bbb3ebc`.

Medians of three runs on the M4 with 65,536 references. RSS includes Python.

| Operation | Previous ms | Current ms | Previous peak MiB | Current peak MiB |
| --- | ---: | ---: | ---: | ---: |
| Commit | 67.97 | 75.97 | 39.06 | 24.89 |
| GC preview | 35.58 | 27.77 | 24.56 | 24.61 |
| Replicate | 194.78 | 158.03 | 32.81 | 24.62 |
| Inspect | 38.47 | 25.88 | 32.39 | 24.47 |
| Verify | 1,632.43 | 35.12 | 24.55 | 24.52 |

The largest gain came from moving payload checks into the stripe walk.
The old verifier opened and hashed 65,536 data references. The stripe
walk reads 256 distinct payloads and checks the metadata of every reference.
The 46× difference here depends on repetition. An all-unique checkpoint
still needs one data read per chunk and more space for the membership table.

The second merge costs time. Commit was slower at both sizes. At 4,096
references, replication also slowed from 126.69 to 152.75 ms. The trials
were separate local runs and filesystem timing varied. These metadata
measurements use tiny chunks and cannot predict training throughput.
Raw samples include both sizes in the [previous build](../bench/apple-m4-protected-bbb3ebc.json)
and [current build](../bench/apple-m4-protected-stream.json).

## Correctness

- `PROPTEST_CASES=3000 make test` passed two randomized dense-oracle checks,
  a seek near the end of a virtual 1 PiB tensor, field arithmetic and randomized erasure checks, a spill checksum test, and 61 integration tests.
  The virtual test checks arithmetic without allocating the tensor. The
  integration suite includes process death on both sides of a rank change,
  a same-length corruption before commit, and GC while a writer is paused.
- The replay test swaps two valid receipts with the same rank, session,
  lengths and chunk set between protected passes. Commit rejects the changed
  order. Peer repair tests remove three data objects, damage parity and delete
  the manifest. They interrupt repair after an object replacement and on
  either side of manifest installation. The catalog stays byte-identical.
- Two Gloo workers train an 11 by 23 FP64 linear layer by input columns. They
  sum partial predictions, save at step 5 and continue to 12. Three new
  workers restore step 5 by output rows and repeat the remaining updates.
  Before restart the test replicated the paged step-5 generation, dropped it from the source,
  ran GC and removed two data objects from the replica. Restore reconstructed
  both in memory. The test repaired and verified the replica after training.
  Each reads its ranges from the uninterrupted step-12 reference. Maximum
  absolute weight difference was 1.11e-16. Adam moments and step passed with
  absolute and relative tolerance 1e-12. Inputs depend only on step and
  column, with per-batch jitter from a CPU generator. The restart begins
  with a different seed and loads the saved generator state. Its final state
  matched the uninterrupted reference byte for byte. Different reduction
  orders can change low bits.
- The page tests cross multiple levels of the block and name trees. They
  cover 64 deterministic byte flips, damaged footers, a coordinator exit
  before the footer, mixed formats and reconstruction of a pair of missing
  chunks by reading just their stripe. One test damages a leaf outside the
  requested window. A disjoint read succeeds and a full scrub and GC fail.
- The metadata regression suite swaps intact manifests, copies a receipt
  between independent stores, replays a fenced attempt and checks rollback
  after loss. It pauses staging before and after the copy to test in-place
  mutations through aliases. A compatibility run built `2f31e20`, opened
  its protected checkpoint and finished its pending epoch with the new reader.
- A separate compatibility check built commit `c604f5c`, saved a flat 9 by 7
  tensor, then used the new reader to verify it, run GC and restore a 5 by 3
  rectangle starting at (2, 1). All values matched.
- `make fuzz` completed 100,000 libFuzzer executions with seed 42, covering
  flat intervals near the u64 limit and rectangular intersections checked
  against independent coordinate arithmetic. It also exercises the parity
  codec with one or two erasures. The AddressSanitizer build
  stalled at startup here. The completed run used coverage instrumentation
  without a sanitizer.

No simulated or physical GPU runs. No multi-host, sustained throughput or
power-loss measurements.
