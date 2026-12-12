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
In the legacy JSON format a degraded read rebuilds the membership table from the index.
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
catalog update can. JSON replication uses the commit serializer. Paged replication copies
the exact manifest bytes and authenticates the destination tree. Replicas
can have different epoch numbers and still identify the same manifest.

Each new session draws 128 random bits from the OS. This distinguishes
receipts from two unrelated directories with identical numeric counters.
The identifier is public. These checks cover accidental substitution
and stale files. They cannot detect replay of a whole directory or replacement
of the catalog together with its contents. For that case the launcher needs
a previously trusted manifest digest outside the store.

## Paged manifest invariants

The flat reader parses and validates the global index even for a single
eight-byte request. A warm local probe with 8,192 chunk descriptors took
4.32 ms at the median and loaded an 812,398 byte JSON manifest. The new
format has to preserve the existing commit and recovery guarantees.

1. Keep one immutable manifest file per epoch. Write children before parents,
   sync the complete file and its directory, then publish the epoch, format
   and root digest together. No index side files can outlive their owner.
2. A fixed-size footer locates a small root. The catalog authenticates the
   root. Each parent authenticates the offset, size, height and digest of its
   children. Check bounds and hashes before parsing any page.
3. Use ordered trees for names and local byte offsets. A packed tile keeps
   its own byte order. Skip unrelated names and blocks without changing
   the tensor intersection algorithm or copying partial unchecked bytes.
4. Selective reads attest only to the visited paths. Verification, selection,
   GC, replication and repair must still walk the complete index. A failed
   mark must stop GC before it removes anything.
5. Replicas preserve the source encoding and digest. Legacy generations keep
   their original reader. A damaged paged file must never fall back to JSON.

### SPG1 file layout

I kept the existing manifest filename and catalog transaction. A separate
lookup file would need its own crash ordering, liveness rules and replica
identity. The writer emits variable-length JSON pages in postorder to a
buffered temporary file. Each link carries a byte offset, length, height and
BLAKE3 digest. Children always precede their parents. The footer contains
the root length as a little-endian u64 followed by four bytes spelling SPG1.

The reader bounds the root length to 4 KiB before allocating. The catalog
digest authenticates the root, including the length of the page area. The
reader checks every child against its parent before following its links.
A bad footer or missing catalog digest fails closed. These checks assume
the catalog itself is trusted.

| Tree | Key | Leaf |
| --- | --- | --- |
| Directory | Tensor name | Up to 16 tensor descriptors |
| Block map | Byte offset in local storage order | Up to 32 ordered blocks |
| Recovery | Stripe number | One stripe's member lengths, hashes and P/Q hashes |

Each branch stores the minimum key of each of up to 32 children. Seek takes
the last minimum no greater than the requested key. A tensor name still has
to match exactly. A block leaf must cover the requested byte. Each paged
lookup retains one branch per level. Each active scan holds one block leaf.
When a requested interval crosses a leaf boundary, the next seek starts at
the previous leaf's exclusive end. Destination offsets stay relative to the
original intersection, including for column-to-row restores.

A directory entry describes one tensor. A flat tensor with one block stores
that block directly in the entry. The first implementation gave every small
tensor separate descriptor and block pages. The links alone made the manifest
for 1,024 small tensors grow to 429,437 bytes. Grouping descriptors and
inlining single blocks reduced that cost. A tensor with more than eight
rectangles gets its own descriptor page so its geometry doesn't burden
unrelated lookups. All rectangles of a requested tensor are still loaded.

A protected block leaf carries the stripe number of each block. If a payload
is unavailable, the reader seeks the recovery tree and reconstructs from
that stripe. Repeating member hashes here costs space, but avoids scanning
all model hashes for one missing object. Reconstructed data must still match
the hash in the block leaf.

A selective read cannot certify the health of an unvisited page. Full
verification walks the entire tree. The catalog grows with retained epochs.

## Streaming coordinator invariants

With 65,536 repeated references, a fresh coordinator process used about
38.5 MiB at commit and 32 MiB during a GC preview. The data fits in one
16-byte object. Reading each receipt into an Index and accumulating those
indexes makes coordinator memory depend on the number of logical ranges.

1. For flat shards, sort by schema ordinal and byte offset.
   Bind the sorted stream to the same session, epoch, rank, attempt and
   training step as the original receipt. Authenticate the entire stream
   before any manifest becomes reachable. Empty ranks still participate.
2. Keep a cursor and one merge head per rank. Limit open files independently
   of worker count. Validate exact coverage, alignment, extent and object
   length as the merge advances. Reject holes, overlaps and bad ordering.
3. Emit the existing SPG1 layout in the same byte order. A coordinator retry
   or a replica must produce the same digest for the same manifest.
4. Sweep only after all retained pages and current receipts have been read
   successfully. A truncated stream or failed checksum at the last record
   must prevent both catalog publication and garbage collection.
5. Keep the existing path for legacy receipts and rectangular writes.
   P/Q needs the global order of distinct payloads before emitting a leaf.

### From sorted receipts to pages

The worker already holds its own block list when it finishes staging. Sorting
there avoids an external sort at commit. New sessions allow SFR1 for flat
receipts unless paging is explicitly disabled. A mixed cohort
can contain both SFR1 and JSON. The coordinator falls back to the in-memory
writer if any rank uses JSON or the output is below the automatic paging
threshold. An old active session keeps its original receipt format.

All integers are little endian. The header contains `SFR1`, the 16-byte
session ID, epoch (u64), rank (u32), attempt (u64), a one-byte step presence
flag and step (u64, zero when absent). Each 48-byte record contains a u32
ordinal in the sorted schema, u32 byte length, u64 byte offset and 32 raw
digest bytes. A final 32-byte BLAKE3 covers the header and all records.
The file length determines the record count.

Under the exclusive store lock each cursor reads 64 records at a time.
The first eight ranks can keep descriptors open across batches. Remaining
ranks reopen on demand. This bounds file usage as world size grows. A min-heap picks
the next range in O(log ranks). One running offset checks coverage.
A bad trailer can surface after several leaves have been written. Those
leaves are in an unpublished temporary file. The catalog stays unchanged.

SPG1 lays out complete levels consecutively. Writing a parent as soon as
its children arrived would change subsequent offsets and the root digest.
Instead, each level holds up to 256 links, enough for 8,192 blocks at
the first level. Overflow goes to an immediately unlinked scratch file.
A length prefix bounds each batch and a running digest checks the entire
file on replay. A crash discards scratch state. Retry starts at the receipts.
This trades temporary disk space and another pass over links for a fixed
amount of buffering per level. The coordinator also holds the schema,
directory links, one cursor per worker and one payload buffer during scrub.

Paged verification, checkpoint selection and GC walk the trees in order.
Unprotected verification can reread a repeated chunk. GC records distinct
filenames and visits current receipts before deleting anything. Protected
scans retain distinct hashes to check stripe ordering and membership.
Packed descriptors still include the geometry of every tile in the tensor.
Audit and local parity repair still rebuild the full index.

## Protected commit and replication invariants

1. Stripe assignment depends on the first occurrence of each distinct digest
   in tensor order. Preserve the stable descending length sort, including
   ties across ranks and tensors. Reject conflicting lengths for a digest.
2. Validate complete coverage and receipt checksums before encoding parity.
   Keep the session locked through a second merge. Both passes must agree
   on the receipt contents. Preserve the exact SPG1 bytes.
3. A paged import must validate the destination manifest against the source
   catalog root and verify every distinct object before publication. Keep
   imported files independent of the source. Retrying after process death
   must reuse valid objects and never expose a partial generation.
4. Budget metadata by distinct objects, schema and worker count. A tensor
   with many references to a few chunks should not require an allocation
   per reference to protect or replicate it.

### Why replay the receipts?

SPG1 places recovery pages first. The last rank can supply a longer block
that changes every stripe boundary. A one-pass writer would have to buffer
the entire block index or change the format. Instead the first merge keeps
one length and first-seen ordinal per digest. Sorting that table gives the
same order as the original stable sort. Encoding reads and hashes each
distinct payload. After syncing parity files the second merge looks up
stripe numbers while emitting leaves. A digest over the ordered receipt
digests must match across passes, even if the replacement stream would
pass its own checksum and cover exactly the same bytes.

The same table used to validate stripe membership during a protected scan
also tells us when to read each payload. Visit the payload once at its
stripe entry. Every reference still has its range, length and membership
checked. The table can be large when every block is unique.

Paged replication copies the manifest into an unretained epoch and scans
that file against the source root before publishing. Crash recovery can
discard this file without affecting any catalog entry. The replica keeps
one inventory entry per distinct filename. A retry of a committed import
checks both trees and all destination objects.

### Repair from another store

The local catalog is the trust anchor. Require a retained peer generation
with the same pinned digest and format, irrespective of epoch or step.
Hold the local exclusive lock and try the peer shared lock without waiting.
Verify the peer inventory before accepting any replacement. Check local
objects first and fetch only damaged or absent ones. Each replacement must
be verified, synced and atomically renamed. Restore damaged metadata last.
No catalog changes. A failed operation may leave a verified subset repaired.
A successful retry must also sync renames observed from a prior attempt.
