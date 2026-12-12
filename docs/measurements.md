# Local measurements

## Durable checkpoint and warm restore

`make bench` on an Apple M4, macOS 27.2.1, Python 3.14.7, PyTorch 2.15.0,
release Rust build with fault hooks disabled. Two Gloo processes, one PyTorch
CPU thread each. [Raw samples](../bench/apple-m4.json) are pairs of save and
restore times in milliseconds.

| Engine | Median durable save | Median warm restore |
| --- | ---: | ---: |
| Stratum | 30.93 ms | 29.33 ms |
| PyTorch DCP | 30.58 ms | 17.21 ms |

Each rank has three FP32 arrays of 2,097,152 elements each. That gives 48 MiB
total for a weight and two moments. Both engines see the same seeded random
values and equal contiguous shards. DCP uses DTensor with Shard(0). Stratum
uses 4 MiB chunks. Each iteration starts with a fresh synced directory so there
are no hits from earlier checkpoints. Tensor allocation and layout setup are
outside the timer. Restore goes into preallocated local storage. The benchmark
checks every restored value after timing.

Both paths wait for synced data, atomic metadata publication, directory fsync
and a final barrier. The DCP writer uses sync_files and adds directory fsync
before and after finish. A reported fsync fallback fails the run. Stratum's
timing includes begin, staging, receipts and commit. This measures elapsed time
through publication, including coordination. It says nothing about training
stall when copies overlap compute. Both paths use ordinary fsync, with no claim
about device caches surviving loss of power.

One warmup, five measured iterations, alternating order. Take the slower rank
for each phase, then the median. The 0.35 ms save difference is smaller than
run-to-run noise. Warm restore was slower in every pair. Stratum checks BLAKE3
and copies out of a scratch buffer on every read. These are candidates for
profiling. This test doesn't isolate their costs. The filesystem cache was
warm and the topology stayed fixed. An earlier development run overlapped
fuzzing and included a 106.58 ms Stratum restore. The table uses a separate
run after the fuzzer and training tests exited.

## Correctness

- `make test` passed the dense planner property test and ten integration tests.
  The matrix fixture writes column ranges with 1, 4 and 9 logical writers and
  restores flat ranges with 1, 2, 6 and 39 logical readers. These are serial
  layout checks. The crash tests use separate processes, including a writer
  paused between data sync and receipt publication while GC tries to run.
- The training test uses real process groups. Two workers train a 23-feature
  linear regressor with sharded FP64 weights. They sum partial predictions
  using Gloo, save at step 5 and continue to 12. Three fresh workers restore
  step 5 and repeat the remaining updates. Each reads only its own ranges from
  the uninterrupted step-12 reference. Maximum absolute weight difference was
  1.11e-16. Both Adam moments and the step scalar passed the same comparison
  with absolute and relative tolerance 1e-12. Changing reduction order can
  change low bits. The inputs are deterministic functions of step and column.
- `make fuzz` completed 100,000 libFuzzer executions with seed 42. It checks
  range continuity, destination offsets and source bounds near zero and the
  upper u64 limit. The AddressSanitizer build stalled at startup here. The
  completed run used coverage instrumentation without a sanitizer.

No simulated or physical GPU runs. No multi-host, sustained throughput,
large-model memory, or power-loss measurements.
