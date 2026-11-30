# STREAMING ARCHITECTURE

> **Format note.** This document describes the streaming module. For the
> current v3 storage format (fixed-width `index.off`, SQLite writer catalog,
> sequential resume cursor, OS file locks), see `STORAGE_ARCHITECTURE.md`.
> Statements below about random access and lock reclaim describe v2 unless
> explicitly marked v3.

## Overview
The streaming module provides recoverable, bounded-memory document token shards with source-verified resume and crash-safe publication.

## Core Components

### 1. TokenShardWriter
**Purpose**: Durable, append-only token shard creation with commit-log recovery.

**Key Features**:
- Staging directory (`shard_id.stage/`) hidden from readers
- Commit log (`commits.jsonl`) with SHA-256 chained records
- Group commit (configurable by document count or bytes)
- Atomic publication via `os.replace()`
- Source-verified resume via prefix hash chain

**State Machine**:
```
NEW → STAGING → COMMITTED* → SEALED → PUBLISHED
              ↓ (crash)
         RECOVERED → COMMITTED*
```
*COMMITTED state persists across crashes via commit log.

**API**:
```python
writer = TokenShardWriter(
    directory, shard_id, tokenizer,
    offset_mode="derived|stored",
    commit_every_documents=1,
    commit_every_bytes=None,
    resume=False,
    reclaim_stale_lock=False,
    failpoint=None  # For testing
)

writer.write(document, ids, offsets)  # Auto-commits per config
writer.commit()  # Force commit
manifest = writer.close()  # Finalize + publish
writer.abandon()  # Clean up without publishing
```

### 2. TokenShardReader
**Purpose**: Two-pass verified reader with bounded-memory iteration and random access.

**Verification** (pass 1):
- Manifest format/version/completion
- SEAL integrity (hash chain)
- File checksums vs manifest
- Index contiguity, counts, hash chain
- File sizes match committed lengths

**Iteration** (pass 2):
```python
for row, ids, offsets in reader.iter_documents():
    yield row, ids, offsets  # Bounded memory
```

**Random Access**:
```python
row, ids, offsets = reader.get_document(ordinal)
# v3: one 32-byte index.off record + one JSONL line.
# v2: first lookup builds a temporary offset index from the JSONL index.
```

**API**:
```python
reader = TokenShardReader(directory, shard_id, tokenizer)
reader.verify()  # Must call before reading
for row, ids, offsets in reader.iter_documents(): ...
row, ids, offsets = reader.get_document(42)
```

### 3. encode_documents()
**Purpose**: High-level document encoding with source-verified resume.

**Features**:
- Handles both `CallbackSink` and `TokenShardWriter`
- Automatic resume verification for writers
- Per-document byte limit enforcement
- Returns processing statistics

**API**:
```python
result = encode_documents(
    documents, tokenizer, sink,
    max_document_bytes=None
)
# result: {processed_documents, verified_resume_documents, sink: sink.close()}
```

### 4. recover_shard()
**Purpose**: Recover interrupted shard to last valid committed state.

**Algorithm**:
1. Acquire the OS file lock (payload is diagnostic only)
2. If published exists → verify and return
3. If stage missing → error
4. If SEAL exists → verify stage, publish
5. Else → load commits, repair torn tail, validate index, return stage

**API**:
```python
recovered_path = recover_shard(
    directory, shard_id,
    reclaim_stale_lock=True,
    tokenizer=tokenizer
)
# Returns Path to stage or published shard
```

## Data Flow

### Write Path
```
encode_documents()
    → tokenizer.encode_bytes(document.data)
    → TokenShardWriter.write()
        → _pack_ids() → ids_handle.write()
        → _offset_bytes() → offsets_handle.write() (if stored)
        → index_handle.write(jsonl_record)
        → auto-commit check
            → commit()
                → fsync data files
                → append commit record
                → fsync commit log
                → update committed state
    → close()
        → final commit
        → validate index
        → hash files
        → write manifest
        → write SEAL
        → os.replace(stage, published)
```

### Read Path
```
read_shard()
    → if manifest.json exists:
        → TokenShardReader.verify()  # Full validation
        → iter_documents() or get_document()
    → else:
        → _legacy_read()  # v1 format
```

### Recovery Path
```
recover_shard()
    → lock.acquire(reclaim_stale=True)
    → if published: verify, return published
    → if SEAL: verify stage, os.replace, return published
    → load_commits(stage, config, repair_tail=True)
        → stream commits.jsonl
        → verify SHA-256 chain, sequence, monotonic counters
        → stop at first invalid (torn tail)
        → if repair_tail: truncate files to committed lengths
        → validate index against repaired state
    → return stage
```

## Offset Modes

### Derived (Default)
- **Storage**: 0 bytes/token
- **Computation**: `_derive_offsets(ids, tokenizer, source_bytes)`
- **Algorithm**: Iterate token IDs, look up piece lengths from tokenizer
- **Constraints**: No special tokens allowed (enforced)

### Stored
- **Storage**: 16 bytes/token (uint64 start, uint64 end)
- **Encoding**: `struct.pack("<QQ", start, end)` with UINT64_MAX for special tokens
- **Special tokens**: Encoded as UINT64_MAX (0xFFFFFFFFFFFFFFFF)
- **Decoding**: `_unpack_offsets()` converts UINT64_MAX → -1

## Commit Log Format

### Record Structure
```json
{
  "record_version": 1,
  "sequence": 42,
  "previous_commit_hash": "abc...",
  "documents": 100,
  "tokens": 25600,
  "source_bytes": 102400,
  "ids_bytes": 51200,
  "index_bytes": 21800,
  "offsets_bytes": 0,
  "source_prefix_hash": "def...",
  "last_document_id": "doc_99",
  "commit_sha256": "ghi..."
}
```

### Chain Integrity
- `commit_sha256 = SHA256(canonical_json(record_without_commit_sha256))`
- `previous_commit_hash` links to prior record
- Sequence numbers monotonic
- Counters monotonic

### Torn Tail Detection
1. Stream-read `commits.jsonl` line by line
2. For each line: parse JSON, extract `commit_sha256`
3. Compute `SHA256(canonical_json(record))` → compare
4. Verify `previous_commit_hash` matches prior
5. Verify sequence increments by 1
6. Verify counters non-decreasing
7. Stop at first failure → truncate at last valid

## SEAL and Manifest

### Manifest (Published Only)
```json
{
  "format": "mink_token_shard",
  "version": 2,
  "tokenizer_hash": "...",
  "vocab_size": 340,
  "max_token_id": 339,
  "token_dtype": "uint16_le",
  "byte_order": "little",
  "special_tokens": {"<|pad|>": 0, "<|bos|>": 1, "<|eos|>": 2},
  "offset_mode": "derived",
  "index_format": "jsonl-v1",
  "completed": true,
  "documents": 100,
  "tokens": 25600,
  "source_bytes": 102400,
  "ids_bytes": 51200,
  "index_bytes": 21800,
  "offsets_bytes": 0,
  "commit_sequence": 100,
  "source_prefix_hash": "abc...",
  "files": {
    "ids.bin": "sha256...",
    "index.jsonl": "sha256...",
    "commits.jsonl": "sha256..."
  }
}
```

### SEAL (Published Only)
```json
{
  "format": "mink_token_shard_seal",
  "version": 1,
  "manifest_sha256": "sha256(manifest.json)",
  "files": { ...same as manifest.files... },
  "seal_sha256": "SHA256(canonical_json(above_without_seal_sha256))"
}
```

### Verification Chain
1. `seal.seal_sha256 == SHA256(canonical_json(seal_without_seal))`
2. `seal.manifest_sha256 == hash_file(manifest.json)`
3. `seal.files == manifest.files`
4. `hash_file(f) == manifest.files[f]` for all files

## Source Identity

### Document Record
```json
{
  "ordinal": 0,
  "document_id": "doc_0",
  "source_id": "synthetic",
  "source_bytes": 1024,
  "source_sha256": "abc..."
}
```

### Prefix Hash Chain
```
H₀ = SHA256("MINK_SOURCE_PREFIX_V1")
Hᵢ = SHA256(Hᵢ₋₁ || canonical_json(source_recordᵢ))
```

### Resume Verification
1. Writer tracks `_resume_needed = committed_documents`
2. On resume, `encode_documents()` verifies each committed document:
   - Reads index record at ordinal
   - Compares all source fields
   - Updates `_verified_prefix`
3. Final check: `_verified_prefix == _resume_needed`

## Locking

### ShardLock
- File: `.{shard_id}.lock` in shard directory
- Payload: `{"format": "mink_shard_lock", "version": 1, "pid": ..., "host": ...}`
- Acquire: `os.open(O_CREAT|O_EXCL|O_WRONLY)` → write payload → fsync
- Stale reclaim: Read existing → check host → `os.kill(pid, 0)` → if ProcessLookupError or WinError 87 → unlink → retry
- Release: Unlink if owned

## Error Hierarchy
```
StorageError
├── CorruptShardError          # Checksum/index/hash failure
├── IncompleteShardError       # Missing stage/published
├── UnsupportedFormatError     # Unknown version/format
├── SourceMismatchError        # Resume prefix mismatch
├── LockContentionError        # Active lock, reclaim failed
├── ExistingShardError         # Published/stage exists
├── RecoveryError              # Missing committed data
└── InvalidShardConfiguration  # Bad params (shard_id, dtype, etc.)
```

## Legacy Format (v1)

### Files
- `{shard_id}.ids` (uint16/uint32 LE)
- `{shard_id}.index.jsonl`
- `{shard_id}.offsets` (optional, 16 bytes/token)
- `{shard_id}.manifest.json`

### Manifest (v1)
```json
{
  "format": "mink_token_shard",
  "version": 1,
  "token_dtype": "uint16_le",
  "include_offsets": true,
  "ids_sha256": "...",
  "index_sha256": "...",
  "offsets_sha256": "...",
  "completed": true
}
```

### Reader
```python
def _legacy_read(directory, shard_id):
    base = directory / shard_id
    manifest = load_json(base.with_suffix(".manifest.json"))
    validate checksums
    for line in index:
        seek-read ids/offsets via byte offsets
        yield row, ids, offsets
```

## Configuration

### TokenShardWriter Parameters
| Parameter | Default | Description |
|-----------|---------|-------------|
| `offset_mode` | `"derived"` | `"derived"` or `"stored"` |
| `commit_every_documents` | `1` | Group commit size |
| `commit_every_bytes` | `None` | Byte-based commit threshold |
| `resume` | `False` | Resume from existing stage |
| `reclaim_stale_lock` | `False` | Reclaim stale lock on acquire |
| `failpoint` | `None` | Testing: `os._exit(86)` at named point |

### hash_file_streaming
| Parameter | Default | Range |
|-----------|---------|-------|
| `block_size` | 1 MiB | 4 KiB - 64 MiB |

## Constants
| Constant | Value |
|----------|-------|
| `FORMAT_VERSION` | 2 |
| `_INITIAL_SOURCE_HASH` | SHA256("MINK_SOURCE_PREFIX_V1") |
| `_INITIAL_COMMIT_HASH` | "0" × 64 |
| `UINT64_MAX` | (1 << 64) - 1 |
| `_FILES` | ("ids.bin", "index.jsonl", "commits.jsonl") |