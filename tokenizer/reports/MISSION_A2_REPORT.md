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
   record, so every random access cost O(N). v3 uses a fixed-width offset index
   for warm lookups; the first read on a new reader still performs full
   verification.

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

### Cold verification versus warm lookup

A new `TokenShardReader` does not verify anything in `__init__`. The first
`get_document()` or `iter_documents()` call invokes `verify()`, which checks the
manifest and SEAL and hashes every shard file before the lookup proceeds. That
cold read therefore costs O(shard size) in bytes hashed and index records
validated, not O(1). Once `_verified` is true, later lookups use the fixed-width
offset index and do not re-verify. An explicit `verify()` call always
re-verifies; the lazy path caches only a successful verification.

Reader statistics separate the two paths:

* `verify_calls`, `verify_file_bytes_hashed`, `verify_index_records`,
  `verify_index_bytes`, `verify_offset_records`, `verify_offset_bytes`
  account for verification work;
* `index_records_read`, `offset_records_read`, `id_bytes_read` account for
  document reads.

`tests/test_random_access.py::test_cold_lookup_verifies_once_then_warm_lookup_is_indexed`
asserts this behavior directly. The storage benchmark records `cold_seconds`
and the cold verification counters separately from `warm_seconds`,
`warm_lookups`, and the warm read counters.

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

`benchmarks/mission_a2/INDEX_SCALING.csv` (fresh run, 4,000 documents,
synthetic, 16 KiB documents, `commit_every_documents=5`):

| Documents | Write | Write docs/s | Verify | Verify docs/s | Three lookups | Index records/lookup |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 0.1376 s | 3,634 | 0.0164 s | 30,399 | 1.49 ms | 1.0 |
| 1,000 | 0.2234 s | 4,477 | 0.0218 s | 45,838 | 1.36 ms | 1.0 |
| 2,000 | 0.4162 s | 4,805 | 0.0385 s | 51,945 | 1.37 ms | 1.0 |
| 4,000 | 0.8105 s | 4,935 | 0.0717 s | 55,803 | 1.39 ms | 1.0 |

Eight times the documents cost about six times the write time and about four
times the verification time. Lookup cost is flat and each lookup reads exactly
one index record. This is consistent with O(N log N) validation/write and O(1)
lookup, not the previous O(N²) behaviour.

Historical note: an earlier closure run recorded 0.296 s (500 docs) and
1.774 s (4,000 docs) for the write column. Those figures came from a different
run on the same host and are superseded by the fresh values above; the earlier
run's exact environment was not recorded, so the fresh CSV is the authoritative
source for this report. The CSV is regenerated by
`tests/test_index_scalability.py` on every run.

The dedicated `test_large_duplicate_detection_is_not_quadratic` test writes
4,000 documents, rejects a duplicate, and asserts that the operation completes
in under 30 seconds; it passed. The test does not record the exact elapsed
time.

### Random access scaling

`benchmarks/mission_a2/RANDOM_ACCESS_SCALING.csv` (fresh run, 103 warm lookups
each, after an explicit verification):

| Documents | Lookups | Seconds | Mean µs/lookup | Index records read | Offset records read |
|---:|---:|---:|---:|---:|---:|
| 500 | 103 | 0.0464 | 451 | 103 | 103 |
| 2,000 | 103 | 0.0469 | 455 | 103 | 103 |
| 8,000 | 103 | 0.0488 | 473 | 103 | 103 |

Sixteen times the documents increase per-lookup cost by about 5%, which is
consistent with fixed per-record I/O plus derived-offset reconstruction. The
number of index records read is exactly one per warm lookup at every size. The
table does not include the one-time verification; the cold cost is measured
separately in the storage benchmark and discussed above.

### Cold versus warm lookup evidence

`benchmarks/mission_a2/STORAGE_SCALABILITY.csv` records, for each target size,
a cold first lookup on a new reader and the remaining warm lookups:

| Target | Cold seconds | Cold verify calls | Bytes hashed | Index records verified | Offset records verified | Warm lookups | Warm seconds | Warm µs/lookup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 MiB | 0.351 | 1 | 135,598,245 | 4,096 | 4,096 | 999 | 3.400 | 3,403 |
| 512 MiB | 2.732 | 1 | 1,084,876,947 | 32,768 | 32,768 | 999 | 3.175 | 3,178 |

The cold lookup hashes every shard file and validates every index/offset record,
so it scales with shard size (0.35 s at 64 MiB, 2.73 s at 512 MiB). The warm
lookups that follow do not re-verify and read exactly one offset record and one
JSONL line each.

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
Python subprocess; memory is OS peak resident memory (`ru_maxrss` where
available, Windows `peak_wset` fallback), not `tracemalloc`. Workload: 16 KiB
deterministic synthetic documents, `commit_every_documents=64`.

| Target | Phase | Documents | Seconds | Throughput | Peak resident |
|---:|---|---:|---:|---:|---:|
| 64 MiB | write | 4,096 | 77.38 | 0.83 MiB/s | 63.4 MiB |
| 64 MiB | verify | 4,096 | 0.391 | 169.6 MiB/s | 54.7 MiB |
| 64 MiB | iterate | 4,096 | 12.38 | 4.68 MiB/s | 73.7 MiB |
| 64 MiB | lookup | 4,096 | 3.400 (999 warm) | 294 lookups/s | 71.1 MiB |
| 512 MiB | write | 32,768 | 631.02 | 0.81 MiB/s | 63.0 MiB |
| 512 MiB | verify | 32,768 | 2.850 | 131.2 MiB/s | 55.3 MiB |
| 512 MiB | iterate | 32,768 | 97.17 | 5.17 MiB/s | 78.4 MiB |
| 512 MiB | lookup | 32,768 | 3.175 (999 warm) | 315 lookups/s | 72.3 MiB |

Eight times the data (64 → 512 MiB) changed peak resident memory by:

* write: 63.4 → 63.0 MiB (flat);
* verify: 54.7 → 55.3 MiB (+0.6 MiB);
* iterate: 73.7 → 78.4 MiB (+4.7 MiB);
* lookup: 71.1 → 72.3 MiB (+1.2 MiB).

The growth is small and consistent with allocator/cache retention, not with
holding the shard or index in memory.

Random-access accounting at both sizes (warm lookups only; the cold lookup's
verification is reported in the cold/warm table above):

| Target | Lookups | Offset records | Offset bytes | JSONL records | JSONL bytes | Offset-index rebuilds | IDs bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 MiB | 999 | 999 | 32,000 | 999 | 329,744 | 0 | 32,703,354 |
| 512 MiB | 999 | 999 | 32,000 | 999 | 332,420 | 0 | 32,703,204 |

Exactly one 32-byte offset record and one JSONL line were read per warm lookup.
No lookup rebuilt the offset index, and the 512 MiB shard was not slower per
lookup than the 64 MiB shard.

The growth is small and consistent with allocator/cache retention, not with
holding the shard or index in memory.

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

| Suite | Collected tests |
|---|---:|
| `test_index_scalability.py` | 9 |
| `test_source_prefix_sequential.py` | 3 (two prefix checks plus the eight-scenario replay) |
| `test_random_access.py` | 6 |
| `test_concurrency.py` | 7 |
| `test_recovery_failpoints.py` | 3 (covering 25 writer + 4 recovery + 2 resume failpoints) |
| `test_compatibility.py` | 6 |
| `test_memory_process.py` | 2 |
| `test_source_identity.py` | 7 |
| `test_memory_scalability.py` | 4 |
| `test_offset_optimization.py` | 4 |
| `test_bpe_training.py` | 10 (Mission B) |
| **Total collected** | **61** (51 Mission A, 10 Mission B) |

`test_streaming.py`, `test_correctness.py`, `test_determinism.py`,
`test_optimization_equivalence.py`, `test_algorithms.py`,
`test_stress_corpus.py`, and `test_crash_recovery.py` are script-style
harnesses with `main()` entry points rather than pytest test functions, so they
are run directly with `python` and are not part of the pytest count.

The canonical command is `python -m pytest -q` from `D:\code\mink\tokenizer`.
The recorded fresh run is **61 passed** with one third-party
`PytestRemovedIn10Warning` from `anyio` (see the final test log in
`benchmarks/mission_a2/pytest-full.log`).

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
* **Cold lookup is not O(1).** The first read through a new reader performs
  full shard verification, so it scales with shard size. Only warm lookups are
  O(1) in document count. This is intentional integrity behavior, not removed
  to improve a benchmark.
* **Peak resident memory is process-level.** On Windows the metric is
  `peak_wset`; on POSIX it is `ru_maxrss`. It includes interpreter startup and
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
