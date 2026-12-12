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

## A deliberately awkward read

`make bench-window` saves a 1 GiB logical tensor built from two alternating
4 MiB CPU buffers. Every logical byte goes through the snapshot queue.
Deduplication leaves 8 MiB of unique payload and a 27,767 byte manifest.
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

## Correctness

- `PROPTEST_CASES=3000 make test` passed two randomized dense-oracle checks,
  a seek near the end of a virtual 1 PiB tensor, field arithmetic and randomized erasure checks, and 35 integration tests.
  The virtual test checks arithmetic without allocating the tensor. The
  integration suite includes process death on both sides of a rank change,
  a same-length corruption before commit, and GC while a writer is paused.
- Two Gloo workers train an 11 by 23 FP64 linear layer by input columns. They
  sum partial predictions, save at step 5 and continue to 12. Three new
  workers restore step 5 by output rows and repeat the remaining updates.
  Before restart the test replicated step 5, dropped it from the source,
  ran GC and removed two data objects from the replica. Restore reconstructed
  both in memory. The test repaired and verified the replica after training.
  Each reads its ranges from the uninterrupted step-12 reference. Maximum
  absolute weight difference was 1.11e-16. Adam moments and step passed with
  absolute and relative tolerance 1e-12. Inputs depend only on step and
  column, with per-batch jitter from a CPU generator. The restart begins
  with a different seed and loads the saved generator state. Its final state
  matched the uninterrupted reference byte for byte. Different reduction
  orders can change low bits.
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
