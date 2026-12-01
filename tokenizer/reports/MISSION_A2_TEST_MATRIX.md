# MISSION A.2 TEST MATRIX

## Scope

Mission A.2 targets four storage defects that were present in the earlier v2
implementation:

1. duplicate-ID detection rescanned prior index records, making large writes
   quadratic;
2. full index validation rescanned the index for each record;
3. resume verification reopened and rescanned the index per committed
   document;
4. `get_document()` scanned the JSONL index from the beginning.

The gates below are evaluated against the format v3 implementation described in
`STORAGE_ARCHITECTURE.md`. A gate is marked PASS only when the listed test was
executed on this working tree.

## Canonical Commands

```powershell
cd D:\code\mink\tokenizer
python -m pytest -q
```

Individual suites can also be run as scripts, for example:

```powershell
$env:PYTHONPATH = 'D:\code\mink\tokenizer\src'
python tokenizer\tests\test_index_scalability.py
```

`tests/conftest.py` and the nine historical lock-debugging scratch files
(`test_acquire_*.py`, `test_lock_reclaim*.py`, `test_pid_*.py`,
`test_dead_pid.py`, `test_hostname.py`) were removed during closure. The active
test tree no longer needs discovery exclusions. `test_crash_recovery.py` keeps
its script entry point but sets `__test__ = False` because its internal
`test_failpoint(failpoint, description)` requires arguments; pytest coverage is
provided by `test_recovery_failpoints.py`.

## Gate Matrix

The canonical suite completed with **74 passed in 102.85 s** (one third-party
`PytestRemovedIn10Warning` from `anyio`, not a project warning).

| Gate | Requirement | Test(s) | Result |
|---|---|---|---|
| A.2.1 | Duplicate IDs are detected without an O(N) prior-index scan | `test_index_scalability.py::test_duplicate_within_new_shard`, `test_duplicate_across_resume_and_restart`, `test_duplicate_after_crash_recovery`, `test_large_duplicate_detection_is_not_quadratic`, `test_duplicate_id_in_published_index_is_rejected` | PASS |
| A.2.1 | Writer-side catalog is derived and rebuilt after loss/corruption | `test_index_scalability.py::test_corrupt_catalog_is_rebuilt` | PASS |
| A.2.1 | Validation and writing scale sub-quadratically on unique IDs | `test_index_scalability.py::test_large_unique_index_and_scaling` | PASS |
| A.2.2 | Resume verification reads the committed prefix sequentially | `test_source_prefix_sequential.py::test_valid_prefix_is_sequential`, `test_out_of_order_replay_rejected` | PASS |
| A.2.2 | Changed content, IDs, order, insertion, deletion, truncation, metadata are rejected | `test_source_prefix_sequential.py` scenarios | PASS |
| A.2.2 | Resume still rejects duplicates after restart and crash recovery | `test_index_scalability.py::test_duplicate_across_resume_and_restart`, `test_duplicate_after_crash_recovery` | PASS |
| A.2.3 | `get_document()` reads one offset record and one JSONL record | `test_random_access.py::test_first_middle_last_and_random`, `test_memory_process.py::test_lookup_reads_one_index_record_per_document` | PASS |
| A.2.3 | First read on a new reader performs one full verification; warm reads do not re-verify | `test_random_access.py::test_cold_lookup_verifies_once_then_warm_lookup_is_indexed`, `test_memory_process.py::test_bounded_process_memory_and_constant_lookup` | PASS |
| A.2.3 | Empty shard, out-of-range ordinals, corrupt offset records, truncated `index.off` are handled | `test_random_access.py::test_empty_shard`, `test_corrupt_offset_index_and_records` | PASS |
| A.2.3 | Derived offset index can be rebuilt and remains equivalent | `test_random_access.py::test_rebuilt_offset_index_after_recovery`, `test_compatibility.py::test_rebuilt_offset_index_is_equivalent` | PASS |
| A.2.4 | Actual process memory stays bounded for 64 MiB and 512 MiB shards | `tools/benchmark_storage_scalability.py` + `STORAGE_SCALABILITY.csv` | PASS (see report) |
| A.2.4 | Test suite asserts real peak working set, not only `tracemalloc` | `test_memory_process.py` | PASS |
| A.2.5 | Two writers on one shard contend; OS lock is released on crash | `test_concurrency.py::test_two_writers_same_shard`, `test_writer_crash_releases_lock_and_resume_works` | PASS |
| A.2.5 | Several contenders, stale PID metadata, independent writers, readers | `test_concurrency.py::test_several_processes_same_lock`, `test_stale_pid_metadata_does_not_block_reuse`, `test_two_independent_writers`, `test_readers_and_active_writer_consistency_model` | PASS |
| A.2.5 | Concurrent recovery is serialised | `test_concurrency.py::test_concurrent_recovery_is_serialised` | PASS |
| A.2.6 | Writer failpoints cover partial data/index/offset/commit/manifest/seal writes | `test_recovery_failpoints.py::test_writer_failpoints` (25 points) | PASS |
| A.2.6 | Recovery failpoints before/after truncation and publication | `test_recovery_failpoints.py::test_recovery_failpoints` (4 points) | PASS |
| A.2.6 | Resume failpoints after verification and before the first new write | `test_recovery_failpoints.py::test_resume_failpoints` (2 points) | PASS |
| A.2.7 | v1 legacy sibling shards remain readable | `test_compatibility.py::test_legacy_v1_readable` | PASS |
| A.2.7 | v2 directories remain readable with random access | `test_compatibility.py::test_v2_readable_and_random_access` | PASS |
| A.2.7 | v2 → v3 migration preserves documents and leaves source untouched | `test_compatibility.py::test_v2_to_v3_migration_preserves_documents_and_source` | PASS |
| A.2.7 | Missing/truncated `index.off` is rejected by a published reader | `test_compatibility.py::test_v3_corrupt_offset_index_rejected` | PASS |

## Benchmark Evidence

| Artifact | Command | Contents |
|---|---|---|
| `benchmarks/mission_a2/INDEX_SCALING.csv` | `python tokenizer\tests\test_index_scalability.py` | 500/1000/2000/4000 documents: write, verify, three-lookup timings, records per lookup |
| `benchmarks/mission_a2/SOURCE_PREFIX_SCENARIOS.csv` | `python tokenizer\tests\test_source_prefix_sequential.py` | eight resume scenarios with replay record counts |
| `benchmarks/mission_a2/RANDOM_ACCESS_SCALING.csv` | `python tokenizer\tests\test_random_access.py` | 500/2000/8000 documents: 103 lookups each, records per lookup |
| `benchmarks/mission_a2/STORAGE_SCALABILITY.csv` | `python tokenizer\tools\benchmark_storage_scalability.py --sizes 64,512 --doc-bytes 16384 --commit-every 64` | fresh-subprocess write/verify/iterate/lookup at 64 and 512 MiB with peak resident memory; lookup rows separate cold verification from warm indexed reads |

## Notes and Limits

* Peak resident memory is `ru_maxrss` where available and the Windows
  `peak_wset` fallback otherwise. It includes interpreter startup and
  allocator retention, so it is conservative rather than a lower bound on
  storage overhead.
* `INDEX_SCALING.csv` and `RANDOM_ACCESS_SCALING.csv` are regenerated by their
  pytest modules on every full-suite run; the report quotes the values from the
  recorded final run. `SOURCE_PREFIX_SCENARIOS.csv` is now also regenerated by
  `test_source_prefix_sequential.py::test_resume_scenarios`, so the canonical
  suite exercises all eight scenarios rather than only the two prefix tests.
* The 512 MiB run is a single synthetic corpus and a single machine; it is not
  a claim about every filesystem or every document-size distribution.
* Failpoint tests exercise process termination (`os._exit`), not power loss.
  Directory fsync and per-document ID checksums are not implemented; see
  `STORAGE_ARCHITECTURE.md` and `CRASH_RECOVERY_AND_DURABILITY.md`.
