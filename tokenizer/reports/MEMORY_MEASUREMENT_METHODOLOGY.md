# MEMORY MEASUREMENT METHODOLOGY

## Storage v3 Benchmark

`tools/benchmark_storage_scalability.py` runs each phase in a fresh Python
subprocess:

| Phase | Work |
|---|---|
| `write` | stream deterministic synthetic documents, encode, write, commit, close, publish |
| `verify` | `TokenShardReader.verify()` including seal and index validation |
| `iterate` | verify, then stream every document and decode the first and last |
| `lookup` | cold first `get_document()` (includes verification), then warm random `get_document()` calls |

The primary metric is the operating system's peak resident memory:

* `resource.getrusage().ru_maxrss` where the `resource` module is available
  (`bytes` on macOS, KiB converted to bytes elsewhere);
* Windows compatibility fallback: `psutil.Process().memory_info().peak_wset`,
  the OS-maintained peak working set, which is the closest Windows equivalent
  of peak resident memory.

Peak resident memory includes interpreter startup, imported modules, allocator
retention, and all per-document token/offset lists. It is conservative and is
not a Python-heap-only number. `tracemalloc` is intentionally not enabled in
timed storage phases; earlier measurements showed it inflated write time by
roughly 6–7×.

## Workload

* Documents are generated deterministically from `(seed, ordinal)` with
  `random.Random(...).randbytes(size)`.
* The 64 MiB and 512 MiB runs use 16 KiB documents and
  `commit_every_documents=64`.
* The corpus is never materialised; the writer consumes one document at a
  time.
* Each size gets a fresh write process; verify, iterate, and lookup each get
  their own fresh process against the published shard.

## Test-Suite Memory Check

`tests/test_memory_process.py` invokes the same benchmark at 2 MiB and 8 MiB
and asserts:

* `peak_process_source` is `"ru_maxrss"` or the Windows fallback
  `"peak_wset"`;
* peak resident memory stays below 256 MiB;
* the 8 MiB verification peak is less than twice the 2 MiB peak plus 32 MiB;
* the first lookup performs exactly one verification and one indexed read,
  while each subsequent lookup reads exactly one offset record and one JSONL
  record without re-verifying.

The older `tests/test_memory_scalability.py` remains as a `tracemalloc`
sanity check, but it is not used as the primary memory evidence.

## Limitations

* Peak resident memory is process-level and can be affected by allocator
  behaviour, filesystem cache accounting, and concurrent host activity.
* On Windows the reported value is the peak working set, not a Linux-style
  `ru_maxrss`; both are OS-maintained peak-resident metrics but they are not
  byte-identical across platforms.
* It is a single high-water mark, not a timeline; brief peaks can be missed or
  retained by the allocator.
* Results are for this Windows host and synthetic workloads, not universal
  capacity claims.
* The benchmark does not measure kernel cache or physical disk cache.
