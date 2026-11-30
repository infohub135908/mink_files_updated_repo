# STORAGE ARCHITECTURE (FORMAT v3)

## Scope

This document describes the implementation in
`tokenizer/src/mink_tokenizer/streaming.py` and
`tokenizer/src/mink_tokenizer/storage.py` as of Mission A.2. It supersedes the
earlier v2 description. Claims here are limited to behaviour exercised by the
test suite and the benchmarks recorded under `tokenizer/benchmarks/mission_a2/`.

## Overview

A shard is written into a staging directory, validated, sealed, and published
with one directory rename. Format v3 adds:

* a fixed-width `index.off` random-access index (32 bytes per document);
* a writer-side SQLite uniqueness catalog, deleted before publication;
* single-pass index validation with disk-backed duplicate detection;
* a sequential source-prefix resume cursor instead of an index rescan per
  document;
* OS-level writer locks instead of PID-based lock-file ownership.

The JSONL index remains the authoritative document metadata. `index.off` and
`catalog.sqlite` are derived and rebuildable; `index.off` is nevertheless
covered by the published manifest and seal so readers can detect corruption.

## Directory Structure

```
shards/
    shard_000001.stage/          # Active staging; never read as a shard
        ids.bin                  # Concatenated token IDs (uint16/uint32 LE)
        index.jsonl              # Authoritative per-document JSONL index
        index.off                # Fixed-width derived random-access index
        offsets.bin              # Optional: stored per-token byte offsets
        commits.jsonl            # Chained SHA-256 commit log
        stage.json               # Staging configuration
        catalog.sqlite           # Writer-only uniqueness/ordinal catalog
    shard_000001/                # Published shard
        ids.bin
        index.jsonl
        index.off
        offsets.bin              # Only in stored-offset mode
        commits.jsonl
        manifest.json            # Metadata + per-file hashes
        SEAL                     # Manifest hash + file hashes
```

`catalog.sqlite` is never copied into the published shard. It is deleted after
the final validation and before `manifest.json`/`SEAL` are written.

## File Formats

### ids.bin

Raw concatenated token IDs. Width is 2 bytes (`uint16_le`) when
`max_token_id <= 65535`, otherwise 4 bytes (`uint32_le`). Little-endian, no
framing. Token IDs 0/1/2 remain PAD/BOS/EOS; IDs 3..258 remain raw bytes.

### index.jsonl

One canonical JSON object per line:

```json
{
  "ordinal": 0,
  "document_id": "doc_0",
  "source_id": "synthetic",
  "source_bytes": 1024,
  "source_sha256": "...",
  "token_start": 0,
  "token_count": 256,
  "ids_byte_start": 0,
  "ids_byte_length": 512,
  "offsets_byte_start": null,
  "offsets_byte_length": null
}
```

`offsets_byte_*` are integers in stored mode and `null` in derived mode.
Ordinals, token starts, and byte starts must be contiguous.

### index.off

A fixed-width array of 32-byte little-endian records:

```
<QQQII
index_offset   uint64  byte offset of the JSONL record in index.jsonl
ids_byte_start uint64  byte offset in ids.bin
token_start    uint64  first token ordinal in the shard
token_count    uint32  number of tokens in the document
source_bytes   uint32  source length for the document
```

One seek plus one JSONL line read is enough for `get_document(ordinal)`.
`index.off` is derived from `index.jsonl`; recovery can rebuild it from the
committed JSONL prefix before publication.

### offsets.bin (optional)

Stored mode writes 16 bytes per token: `<QQ` start/end. `UINT64_MAX` encodes
`-1`, used for special tokens. Derived mode does not create or seal this file.

### commits.jsonl

One canonical JSON record per commit. Format v3 uses `record_version: 2` and
includes `index_off_bytes`:

```json
{
  "record_version": 2,
  "sequence": 1,
  "previous_commit_hash": "000...",
  "documents": 1,
  "tokens": 256,
  "source_bytes": 1024,
  "ids_bytes": 512,
  "index_bytes": 218,
  "offsets_bytes": 0,
  "index_off_bytes": 32,
  "source_prefix_hash": "abc...",
  "last_document_id": "doc_0",
  "commit_sha256": "def..."
}
```

`commit_sha256 = SHA256(canonical_json(record_without_commit_sha256))`.
Records chain through `previous_commit_hash` and strictly increase `sequence`.
`index_off_bytes` must equal `documents * 32` in v3.

### stage.json / manifest.json

`stage.json` contains the format version, tokenizer hash, vocabulary size,
maximum token ID, dtype, byte order, special-token map, offset mode,
`index_format: "jsonl-v1"`, and `offset_index: "fixed32-v1"`.

`manifest.json` adds completion, document/token/source counters, commit
sequence, source-prefix hash, and SHA-256 hashes of every published file
including `index.off` (and `offsets.bin` when stored).

### SEAL

```json
{
  "format": "mink_token_shard_seal",
  "version": 1,
  "manifest_sha256": "...",
  "files": { "...": "..." },
  "seal_sha256": "SHA256(canonical_json(above_without_seal_sha256))"
}
```

Readers require `seal.files == manifest.files`, a valid seal digest, a valid
manifest hash, and matching hashes for every file.

## Writer

### Construction

1. Validate shard ID and tokenizer-derived dtype.
2. Acquire an OS file lock on `.{shard_id}.lock`.
3. Reject an existing published shard.
4. For a new shard, create the staging directory and empty files.
5. For `resume=True`, require a v3 staging directory, validate `stage.json`,
   delete any stale catalog, load and validate the commit chain, truncate
   uncommitted tails, rebuild a missing/short `index.off`, and open a
   sequential cursor over the committed JSONL prefix.

### write()

1. Insert `document_id` into `catalog.sqlite`; a primary-key conflict raises
   `SourceMismatchError` immediately.
2. Validate token IDs, offset count/ranges, and derived-offset equality.
3. Append IDs, optional offsets, the JSONL row, and the 32-byte offset record.
4. Update in-memory counters and the source-prefix hash.
5. Commit when the document or byte interval is reached.

If validation fails after the catalog insert, the row is removed from the
catalog. If the process crashes, the catalog is discarded and rebuilt from the
committed index on resume.

### commit()

1. fsync `ids.bin`, `index.jsonl`, `index.off`, and optional `offsets.bin`.
2. Append a chained commit record and fsync `commits.jsonl`.
3. Publish the new committed state in memory.
4. Commit the SQLite catalog.

A crash between the data fsync and the commit append leaves uncommitted data
that recovery truncates. A crash after the commit fsync preserves the commit;
a stale catalog is rebuilt.

### close()

1. Final commit, close handles, close and delete the catalog.
2. Re-validate the full committed index with a temporary SQLite uniqueness
   database.
3. Hash every published file.
4. Write `manifest.json` and `SEAL` atomically.
5. `os.replace(stage, published)`.
6. Re-open and verify the published shard.

### Resume verification

`encode_documents()` replays the committed source prefix in original order.
Each `verify_source_prefix(document, ordinal)` reads exactly one next JSONL
line through an open cursor, compares all source fields, and advances a
rolling hash. The final hash must equal the committed `source_prefix_hash`.
No per-document index rescan occurs. Writer stats expose
`resume_index_records_read` and `resume_index_bytes_read`.

## Reader

`TokenShardReader.verify()` checks format/version/completion, encoding fields,
the optional tokenizer hash, SEAL, every manifest file hash, index contiguity,
offset-index agreement, duplicate document IDs, source-prefix hash, and final
file lengths.

`iter_documents()` and `get_document()` lazily call `verify()` on the first
read of a new reader. That first read therefore includes the full verification
pass above; its cost scales with shard size. After verification succeeds,
`iter_documents()` streams the JSONL index, and `get_document(ordinal)` on v3
seeks to `ordinal * 32` in `index.off`, reads one record, seeks to
`index_offset` in `index.jsonl`, reads one line, cross-checks the record, then
reads only that document's IDs and offsets. Reader stats separate lazy
verification (`verify_calls`, `verify_file_bytes_hashed`,
`verify_index_records`, `verify_offset_records`) from per-lookup reads
(`index_records_read`, `offset_records_read`, `id_bytes_read`). An explicit
`verify()` call always re-verifies; the lazy path caches only success.

For a format v2 shard, the first `get_document()` builds a temporary
`index.off` from the JSONL index in the system temp directory. The published v2
shard is never modified. `close()` removes the temporary directory.

## Locking

`ShardLock` uses `msvcrt.locking` on Windows and `fcntl.flock` on POSIX. The
kernel owns the lease: a crashed process releases it automatically, and a
reused PID cannot be mistaken for the previous owner. The 512-byte lock file
payload (`pid`, `host`, `mechanism`) is diagnostic only. `reclaim_stale` is
accepted for compatibility but is not required for correctness. Lock files are
retained after release; deleting a lock file that another process may have
open is unsupported.

## Recovery

`recover_shard()` takes the same OS lock and handles:

* published shard: verify and return it;
* staged shard with `SEAL`: verify, publish with `os.replace`, verify again;
* staged shard without `SEAL`: truncate to the last valid commit, rebuild
  `index.off` if needed, validate the committed index, and return the stage.

Writer failpoints use `os._exit(86)`; recovery failpoints use `os._exit(87)`.
They cover partial writes to IDs, offsets, JSONL index, offset index, commit
log, manifest, and SEAL, plus publication and recovery boundaries.

## Complexity

| Operation | v2 | v3 |
|---|---|---|
| Duplicate check per document | scan prior index records, O(N) | SQLite primary key, O(log N) |
| Full index validation | duplicate rescan per record, O(N²) | one pass + SQLite, O(N log N) |
| Resume prefix verification | reopen and scan `ordinal+1` lines per document, O(N²) | one sequential cursor, O(N) |
| First read on a new reader | full verify | full verify (unchanged integrity check) |
| Warm random document lookup | scan index from start, O(N) | one offset record + one JSONL line, O(1) |
| Reader verification memory | bounded by line/block buffers | same, plus bounded SQLite cache |

## Durability Boundary

The implementation distinguishes process-crash recovery from power-loss
durability:

* Process crashes are recovered by truncating to the last fsynced commit and
  rebuilding derived structures. This is exercised with failpoints.
* File contents are fsynced before their commit record. The containing
  directory is not fsynced, so a power loss may lose a rename or newly created
  directory entry. No power-loss durability is claimed.
* Commit records cover counters and the source-prefix hash, not a per-document
  hash of the committed ID bytes. A same-length bit flip inside an
  already-committed `ids.bin` region is not detected by resume alone; the
  published manifest/SEAL detects it at verification time.
* `index.off` is derived and can be rebuilt before publication. After
  publication it is sealed; rebuilding it requires re-sealing, which the test
  helper does explicitly.

## Compatibility

* v3 is the write format.
* v2 directories remain readable, including random access through a temporary
  derived offset index.
* v1 sibling-file shards remain readable through `_legacy_read()`.
* `migrate_shard_v2_to_v3()` copies a published v2 shard into a new v3
  directory, builds `index.off`, writes a single commit record, seals the
  result, and verifies it. The source shard is not modified.
