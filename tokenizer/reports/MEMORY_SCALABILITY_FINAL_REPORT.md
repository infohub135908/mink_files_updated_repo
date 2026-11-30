# MEMORY SCALABILITY FINAL REPORT (HISTORICAL, SUPERSEDED)

## Status

This report records an early `tracemalloc`-only measurement of the v2 storage
implementation. It is superseded by `MISSION_A2_REPORT.md`, which measures OS
peak working set in fresh subprocesses for 64 MiB and 512 MiB shards.

The numbers below are **Python traced allocations**, not process memory. They
exclude the interpreter, imported modules, allocator retention, and OS file
cache. The original summary "peak memory remains under 2.5 MB" must not be
read as a process-memory claim.

## Historical Measurements

Method: one fresh process per operation, `tracemalloc` peak, synthetic
documents of 1 KiB. These figures describe v2 and were not re-run for v3.

| Operation | Documents | Peak traced | Note |
|---|---:|---:|---|
| Verification | 100 | 1.32 MB | stream-hash files and validate index line by line |
| Iteration | 100 | 1.32 MB | seek-read one document at a time |
| Random access (20 lookups) | 100 | 1.32 MB | v2 scanned the JSONL index per lookup |
| Write, group commit 100 | 1,000 | 2.22 MB | commit buffers, not the full shard |

The original report also projected 10 MB and 100 MB rows at 1.3–3 MB. Those
rows were projections, not measurements, and are omitted here.

## What Changed in v3

* Random access no longer scans the JSONL index. A published 32-byte
  `index.off` record plus one JSONL line is read per lookup.
* Duplicate detection and index validation use a disk-backed SQLite catalog
  instead of repeated in-memory index scans.
* Resume verification uses one sequential cursor instead of reopening the
  index per committed document.

The v3 structures are bounded by line buffers, the SQLite cache, and one
document's IDs, not by the number of documents or total shard size.

## Current Evidence

`benchmarks/mission_a2/STORAGE_SCALABILITY.csv` reports OS peak working set
for 64 MiB and 512 MiB shards:

| Phase | 64 MiB | 512 MiB |
|---|---:|---:|
| write | 63.9 MiB | 63.1 MiB |
| verify | 54.8 MiB | 56.0 MiB |
| iterate | 74.1 MiB | 78.6 MiB |
| lookup (1,000) | 72.0 MiB | 72.5 MiB |

The small growth from 64 to 512 MiB is consistent with allocator and cache
retention, not with materialising the shard. See `MISSION_A2_REPORT.md` and
`MEMORY_MEASUREMENT_METHODOLOGY.md` for commands and limitations.

## Limits

* The historical rows were not re-measured after the v3 changes.
* `tracemalloc` is useful for locating Python allocations but is not a
  process-memory metric.
* Peak working set is a single high-water mark and includes interpreter and
  allocator overhead.
* No power-loss or kernel-cache behaviour is measured here.
