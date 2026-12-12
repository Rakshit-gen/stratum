# Recovering a checkpoint

A job can restart while a file is still missing. When a requested block fails
its length or BLAKE3 check, a protected reader reconstructs it in memory,
checks the result against the committed digest and copies the requested slice.
Other readers still see the damaged file. Repair is a separate operation.

## Choosing protection

Pass `stripe_width=8` to `Store.begin` to store two additional objects per
eight distinct data objects. The default is off. Widths from 2 through 255
are supported. On eight equally sized chunks, P and Q add 25% payload space.
The final group may have fewer members. A single-member tail costs two more
copies. Uneven chunks are padded to the longest member for parity calculations.

The coordinator verifies inputs and builds parity under the exclusive lock
before publishing the manifest. This adds a full read and holds up new writes.
The [local benchmark](measurements.md) measures that cost. A job that wants
cheap, frequent snapshots can protect only the generations it plans to keep.

## Inspecting damage

The Rust binary uses the same locks and validation as the Python binding. Run
`make build` once. These commands assume a store in `/data/run` and epoch 7.

```sh
bin=target/release/stratum
$bin /data/run status
$bin /data/run inspect 7
$bin /data/run audit 7
$bin /data/run verify 7
```

- `audit` reads the complete generation. It reports logical tensor bytes,
  distinct data bytes, distinct parity bytes and damaged filenames by stripe.
  Byte totals describe the expected payload, excluding metadata. A shared file
  can appear in several stripes or generations. The report concerns one epoch.
- `verify` exits nonzero for damage, even if a restore would succeed. Use it
  when a script needs a pass or fail result. An audit with no damage has
  `repairable=true` because there is no unresolved loss.
- `progress` examines an active epoch and scrubs its current rank receipts.
  Before commit, recovery uses [rank replacement](../README.md#replacing-one-worker).

## Repairing a retained epoch

```sh
$bin /data/run repair 7
$bin /data/run verify 7
$bin /data/run gc-plan
```

Repair refuses a generation with more than two losses in a stripe. It first
checks all stripes, then decodes affected groups. Files that cannot be opened
because of permission or device errors stop the operation. A lost, truncated
or checksum-invalid file can be replaced. Every replacement has to match the
original digest. A temporary file is synced before atomic rename. The directory
is synced before success. The result is a count of replaced files.

The transaction boundary here is a single file. If repair dies midway, repeat
it. Already restored files will pass verification. Repair holds the exclusive
store lock, so schedule a full scrub with that pause in mind. The `gc-plan`
command reports currently reclaimable names and file sizes. A later `gc`
recomputes reachability while holding the lock. Neither drops a generation.

## Keeping an independent copy

Create the destination on another mounted filesystem and ensure its parent
directory entry is durable. These commands expect both directories to exist.

```sh
$bin /data/run replicate 7 /backup/run
$bin /backup/run status
```

The returned `epoch` belongs to the destination. Use it with `verify` and
`Store.restore` there. The destination must be idle. The source stays readable.
The copy holds a shared source lock and tries to acquire the destination lock
without waiting. A busy destination is a retryable error.

Replication verifies destination objects before reusing them and verifies
missing objects while copying them from the source. It never links across the
two directories. A damaged existing destination object stops the operation.
Repair that store first. A retry after a crash rechecks existing bytes and
returns the same epoch if the same manifest is still retained. GC can remove
partial files between attempts. The next attempt simply copies them again.

Local parity cannot protect a lost catalog, a destroyed manifest, or an
unavailable volume. An independent copy is useful only if the destination
survives the failure. All automated tests here use two local directories.
There is no network protocol, off-host durability claim or automatic failover.
