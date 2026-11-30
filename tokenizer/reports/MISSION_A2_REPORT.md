# MISSION A.2 REPORT — STORAGE SCALING AND RANDOM ACCESS

## Verdict

**MISSION A.2: COMPLETE**

Every acceptance gate in `MISSION_A2_TEST_MATRIX.md` passed on this working
tree. The v3 storage format removes the four quadratic behaviours targeted by
the mission, and the 64 MiB / 512 MiB process-memory benchmark shows bounded
peak working set and flat random-access cost.

This verdict is limited to process-crash recovery and the synthetic workloads
listed below. It is not a power-loss durability claim; see
`CRASH_RECOVERY_AND_DURABILITY.md`.

## Baseline Defects

The earlier v2 implementation had four scaling defects:

1. `TokenShardWriter.write()` scanned prior index records to reject duplicate
   document IDs, so writing N documents cost O(N²).
2. Final index validation rescanned the index for every record, again O(N²).
3. Resume verification reopened and scanned `ordinal + 1` JSONL lines for each
   committed document, so a full resume cost O(N²).
4. `TokenShardReader.get_document()` scanned the JSONL index from the first
   record, so random access cost O(N).

## Implementation

### Fixed-width offset index (`index.off`)

Each document has one 32-byte little-endian record:

```
<QQQII  index_offset, ids_byte_start, token_start, token_count, source_bytes
```

`get_document(ordinal)` seeks to `ordinal * 32`, reads one record, seeks to
`index_offset` in `index.jsonl`, reads one line, then reads only that
document's IDs. `index.off` is derived from the authoritative JSONL index and
is covered by the manifest and SEAL after publication.

### Disk-backed uniqueness catalog

The writer inserts each `document_id` into a SQLite primary-key table in the
staging directory. A conflict raises `SourceMismatchError` immediately, so the
duplicate check is O(log N) instead of a prior-index scan. The catalog is
deleted before publication and rebuilt from the committed JSONL prefix on
resume; it is never part of a published shard.

### Single-pass validation

`_validate_index()` reads the JSONL index once, checks ordinals/token/byte
contiguity, cross-checks each `index.off` record, and detects duplicate IDs
with a temporary SQLite database. Memory is bounded by line buffers and the
database cache, not by the number of documents.

### Sequential resume cursor

`verify_source_prefix()` keeps an open cursor over the committed JSONL prefix
and a rolling source-prefix hash. Each committed document is verified against
exactly the next record; the final hash must equal the committed
`source_prefix_hash`. Writer stats expose `resume_index_records_read` and
`resume_index_bytes_read`.

### OS-level writer lock

`ShardLock` now uses `msvcrt.locking` on Windows and `fcntl.flock` on POSIX.
The lock payload (PID/host) is diagnostic only; the kernel releases the lease
when the process exits, including `os._exit()`. This removes the PID-reuse
ambiguity of the earlier bespoke lease.

## Acceptance Evidence

### Index scaling

`benchmarks/mission_a2/INDEX_SCALING.csv` (4,000 documents, synthetic):

| Documents | Write | Write docs/s | Verify | Verify docs/s | Three lookups | Index records/lookup |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 0.296 s | 1,690 | 0.0157 s | 31,817 | 1.37 ms | 1.0 |
| 1,000 | 0.519 s | 1,927 | 0.0236 s | 42,317 | 1.41 ms | 1.0 |
| 2,000 | 0.880 s | 2,273 | 0.0409 s | 48,949 | 1.55 ms | 1.0 |
| 4,000 | 1.774 s | 2,255 | 0.0760 s | 52,623 | 1.56 ms | 1.0 |

Eight times the documents cost about six times the write time and about five
times the verification time. Lookup cost is flat and each lookup reads exactly
one index record. This is consistent with O(N log N) validation/write and O(1)
lookup, not the previous O(N²) behaviour.

The dedicated `test_large_duplicate_detection_is_not_quadratic` test writes
4,000 documents, rejects a duplicate, and asserts that the operation completes
in under 30 seconds; it passed. The test does not record the exact elapsed
time.

### Random access scaling

`benchmarks/mission_a2/RANDOM_ACCESS_SCALING.csv` (103 lookups each):

| Documents | Lookups | Seconds | Mean µs/lookup | Index records read | Offset records read |
|---:|---:|---:|---:|---:|---:|
| 500 | 103 | 0.0462 | 448 | 103 | 103 |
| 2,000 | 103 | 0.0481 | 467 | 103 | 103 |
| 8,000 | 103 | 0.0552 | 535 | 103 | 103 |

Sixteen times the documents increase per-lookup cost by about 20%, which is
consistent with fixed per-record I/O plus derived-offset reconstruction. The
number of index records read is exactly one per lookup at every size.

### Resume-prefix scenarios

`benchmarks/mission_a2/SOURCE_PREFIX_SCENARIOS.csv`:

| Scenario | Outcome | Replay records | Processed |
|---|---|---:|---:|
| valid unchanged | accepted | 60 | 40 |
| modified content | rejected at record 31 | 31 | 0 |
| changed document ID | rejected at record 11 | 11 | 0 |
| reordered documents | rejected at record 11 | 11 | 0 |
| inserted document | rejected at record 6 | 6 | 0 |
| removed document | rejected at record 21 | 21 | 0 |
| truncated source | rejected at record 50 | 50 | 0 |
| changed source metadata | rejected at record 16 | 16 | 0 |

The replay count is the sequential position of the mismatch; no scenario
rescans the index from the start. `valid_unchanged` replays the full committed
prefix (60) before processing 40 new documents.

### 64 MiB / 512 MiB process memory

`benchmarks/mission_a2/STORAGE_SCALABILITY.csv`. Each phase ran in a fresh
Python subprocess; memory is the OS peak working set (`peak_wset`), not
`tracemalloc`. Workload: 16 KiB deterministic synthetic documents,
`commit_every_documents=64`.

| Target | Phase | Documents | Seconds | Throughput | Peak WSET |
|---:|---|---:|---:|---:|---:|
| 64 MiB | write | 4,096 | 96.49 | 0.66 MiB/s | 63.9 MiB |
| 64 MiB | verify | 4,096 | 0.377 | 169.6 MiB/s | 54.8 MiB |
| 64 MiB | iterate | 4,096 | 13.67 | 4.68 MiB/s | 74.1 MiB |
| 64 MiB | lookup | 4,096 | 3.739 (1,000 lookups) | 267 lookups/s | 72.0 MiB |
| 512 MiB | write | 32,768 | 831.78 | 0.62 MiB/s | 63.1 MiB |
| 512 MiB | verify | 32,768 | 3.903 | 131.2 MiB/s | 56.0 MiB |
| 512 MiB | iterate | 32,768 | 99.00 | 5.17 MiB/s | 78.6 MiB |
| 512 MiB | lookup | 32,768 | 3.428 (1,000 lookups) | 292 lookups/s | 72.5 MiB |

Eight times the data (64 → 512 MiB) changed peak working set by:

* write: 63.9 → 63.1 MiB (flat);
* verify: 54.8 → 56.0 MiB (+1.2 MiB);
* iterate: 74.1 → 78.6 MiB (+4.5 MiB);
* lookup: 72.0 → 72.5 MiB (+0.5 MiB).

The growth is small and consistent with allocator/cache retention, not with
holding the shard or index in memory.

Random-access accounting at both sizes:

| Target | Lookups | Offset records | Offset bytes | JSONL records | JSONL bytes | Offset-index rebuilds | IDs bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 MiB | 1,000 | 1,000 | 32,000 | 1,000 | 329,744 | 0 | 32,736,090 |
| 512 MiB | 1,000 | 1,000 | 32,000 | 1,000 | 332,420 | 0 | 32,735,940 |

Exactly one 32-byte offset record and one JSONL line were read per lookup. No
lookup rebuilt the offset index, and the 512 MiB shard was not slower per
lookup than the 64 MiB shard.

### Concurrency and recovery

`tests/test_concurrency.py` (7 tests) covers two writers on one shard, six
contenders on one lock, crash-then-resume, stale PID metadata, independent
writers, readers concurrent with an active writer, and serialised concurrent
recovery. `tests/test_recovery_failpoints.py` covers 25 writer failpoints, 4
recovery failpoints, and 2 resume failpoints using `os._exit()`.

### Compatibility

`tests/test_compatibility.py` (6 tests) confirms:

* the preserved v1 legacy fixture is readable through `read_shard()`;
* v2 directories are readable and support random access through a temporary
  derived index in the system temp directory;
* v2 → v3 migration copies every document and leaves the source untouched;
* missing/truncated `index.off` and a manifest with a missing file hash are
  rejected after publication.

Token IDs 0/1/2 remain PAD/BOS/EOS, IDs 3–258 remain raw bytes, and the JSONL
index remains the authoritative document metadata.

## Test Inventory

Executed on this working tree:

| Suite | Tests |
|---|---:|
| `test_index_scalability.py` | 9 |
| `test_source_prefix_sequential.py` | 10 |
| `test_random_access.py` | 5 |
| `test_concurrency.py` | 7 |
| `test_recovery_failpoints.py` | 31 failpoints (25 + 4 + 2) |
| `test_compatibility.py` | 6 |
| `test_memory_process.py` | 2 |
| `test_bpe_training.py` | 10 (Mission B) |
| Earlier suites (`test_streaming`, `test_correctness`, `test_determinism`, `test_optimization_equivalence`, `test_algorithms`, `test_stress_corpus`, `test_offset_optimization`, `test_source_identity`, `test_memory_scalability`) | unchanged, passing |

The canonical command is `python -m pytest -q` from `D:\code\mink\tokenizer`.
The full suite completed with **59 passed in 109.08 s** on this working tree
(including the Mission B storage-integration test).

## Limitations

* **Throughput is encoding-bound.** The write phase encodes 16 KiB of random
  bytes per document with the native fast BPE encoder and fsyncs every 64
  documents. The 0.62–0.66 MiB/s figure is a property of this workload and
  host, not a storage ceiling.
* **Power-loss durability is not claimed.** Files are fsynced before the
  commit record, but containing directories are not fsynced and directory
  metadata durability after `os.replace()` is not proven.
* **Committed ID bytes are not per-document checksummed in the commit log.**
  A same-length bit flip in an already-committed `ids.bin` region is detected
  by the published manifest/SEAL at verification time, not by resume alone.
* **Single host, single synthetic distribution.** The 512 MiB run used 16 KiB
  documents on this Windows/NTFS volume. Results are not universal capacity
  claims.
* **The benchmark host was not quiet.** Light test collection and report
  writing overlapped the 64 MiB and 512 MiB runs. Peak working set is
  unaffected, but the throughput columns are indicative rather than a
  controlled quiet-host measurement.
* **`peak_wset` is process-level.** It includes interpreter startup and
  allocator retention; it is conservative, not a lower bound on storage
  overhead.
* **v1 is read-only.** There is no v1 migration helper; v2 → v3 migration is a
  full copy, not an in-place rewrite.

## Reproduction

```powershell
cd D:\code\mink\tokenizer
python -m pytest -q

$env:PYTHONPATH = 'D:\code\mink\tokenizer\src'
python tokenizer\tests\test_index_scalability.py
python tokenizer\tests\test_source_prefix_sequential.py
python tokenizer\tests\test_random_access.py
python tokenizer\tools\benchmark_storage_scalability.py --sizes 64,512 `
    --doc-bytes 16384 --commit-every 64 `
    --work-root tokenizer\benchmarks\mission_a2\storage-run --keep `
    --output tokenizer\benchmarks\mission_a2\STORAGE_SCALABILITY.csv
```

The `--keep` directory is about 1.1 GiB at these sizes and can be deleted after
inspecting the CSV.
