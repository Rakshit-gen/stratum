# Recovering a checkpoint

A job can restart while a file is still missing. When a requested block fails
its length or BLAKE3 check, a protected reader reconstructs it in memory,
checks the result against the committed digest and copies the requested slice.
Other readers still see the damaged file. Repair is a separate operation.

## Choosing a restart point

Run `target/release/stratum /data/run select` or call `store.select()` on one
coordinator. It checks retained epochs in descending publication order, reads
the full payload and parity of each candidate, and stops at the first clean
generation. The result lists rejected epochs and reasons. If none qualify,
`selected` is null. Treat permission and device errors as operator failures.
They stop selection.

Epoch order belongs to the store. Importing an older checkpoint can give
it a newer epoch. Check the returned training step before deciding whether
to resume. Reported steps are optional and come from the writers. They are
independent of the optimizer counter stored as tensor data.

Broadcast the same decision to all ranks. For a job that allows fallback
to an earlier clean epoch, a Gloo restart can look like this.

```python
decision = [store.select() if dist.get_rank() == 0 else None]
dist.broadcast_object_list(decision, src=0)
ticket = decision[0]["selected"]
if ticket is None:
    raise RuntimeError(decision[0]["rejected"])
store.restore(ticket["epoch"], local_views, expected_root=ticket["root"])
```

The root is the BLAKE3 digest of the JSON manifest or the SPG1 root page.
Passing it prevents
a rank with the wrong store from silently loading a different checkpoint at
the same epoch. It does not pin files between calls. If a generation is
retired or damaged after selection, handle the error as a group. Do not let
a single rank pick another epoch. The example assumes a working process
group. Production launchers must handle failed collectives and timeouts.

Ordinary restore always targets the requested epoch. Selection skips even
repairable damage. An operator may prefer to repair the newest checkpoint
or attempt a degraded read with a previously recorded root. Older manifests
whose catalog has no digest remain available by explicit epoch. Inspect
`status()["roots"]` for the bound epochs, keyed by decimal strings.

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

For paged checkpoints, a local restore verifies only the pages it visits.
Audit, verification, selection and GC walk the complete manifest. A damaged
metadata page stops that walk. Parity protects payload objects only. Use
a separate replica if a manifest page fails its checksum.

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

## Repair from a peer

Suppose a stripe has lost three chunks, or a manifest page fails its
checksum. If the local catalog still has the retained root, use a second
store that retained the same generation.

```sh
$bin /data/run repair-from 7 /backup/run
```

The equivalent Python call is `store.repair_from(7, "/backup/run")`.
The epoch argument is local. The returned `peer_epoch` can differ. The other
fields count replaced data and parity files (`repaired_objects`), their
total bytes (`repaired_bytes`) and whether the manifest was replaced
(`replaced_manifest`). Metadata bytes are excluded.

The donor must have a readable catalog and matching manifest. The local
catalog must pin its digest. The operation holds the local exclusive lock
and tries a shared lock on the peer. Retry if the peer is busy. Each local
object is checked first, so a peer missing a different chunk can still
help. If both stores lack a required object the operation fails. It does
not combine partial stripes from the two stores.

Verified replacements survive an interrupted run. Retry the same command
to finish. The manifest is installed last and the local epoch is verified
before success. Neither store changes epoch numbers. If the local catalog
is gone, use the independent store directly.

## Interrupted index build

Check the catalog before retrying. If the epoch is active, use
`store.progress(epoch, scrub=True)`. An interrupted receipt write leaves
the rank unprepared. A checksum failure in a published receipt appears
under `damaged`. Replace that attempt and prepare it again from the same
training step. Both GC and its preview refuse to proceed with a damaged
current receipt.

If all ranks are prepared, retry commit. It rebuilds the index from the
beginning and discards any unpublished manifest for that epoch. Temporary
link files disappear when the process closes them. GC can reclaim leftover
manifest fragments. Leave retained manifests and the catalog in place.
