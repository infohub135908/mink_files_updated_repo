# BENCHMARK METHODOLOGY

## General Rules

* Inputs are generated synthetic data with recorded seeds; no GPT-Nano,
  Microcore, or external tokenizer artifacts are read.
* Each major measurement runs in a fresh Python subprocess.
* Timed phases do not enable `tracemalloc`. Instrumented allocation runs are
  reported separately and are not compared with normal timings.
* Throughput is computed from measured wall time with `time.perf_counter`.
* Process memory is OS peak resident memory (`ru_maxrss` where available,
  Windows `peak_wset` fallback), not only `tracemalloc`.
* Deterministic runs must produce identical tokenizer/corpus hashes before a
  throughput row is accepted.

## Storage v3

Tool: `tokenizer/tools/benchmark_storage_scalability.py`

```powershell
$env:PYTHONPATH = 'D:\code\mink\tokenizer\src'
python tokenizer\tools\benchmark_storage_scalability.py --sizes 64,512
```

Output: `benchmarks/mission_a2/STORAGE_SCALABILITY.csv`.

Each target size runs four fresh processes: write, verify, iterate, lookup.
The lookup process measures a cold first `get_document()` (which includes full
verification) separately from the warm indexed lookups, and records the bytes
hashed and index/offset records read for each. The workload is deterministic
synthetic bytes, 16 KiB per document, `commit_every_documents=64`. See
`MEMORY_MEASUREMENT_METHODOLOGY.md`.

## BPE Training

Tool: `tokenizer/tools/benchmark_bpe_training.py`

```powershell
$env:PYTHONPATH = 'D:\code\mink\tokenizer\src'
python tokenizer\tools\benchmark_bpe_training.py --sizes-mib 1,4 --vocab-size 512 --repeats 2
```

Output: `benchmarks/mission_b/BPE_TRAINING_SCALABILITY.csv`.

Every run is a fresh subprocess. Each configuration is repeated; the tool
fails if tokenizer hashes or corpus fingerprints differ between repeats. The
reference trainer is run only at the smallest size because it recounts the
whole corpus for every merge.

## Existing Tokenizer Benchmarks

`tools/benchmark_tokenizer.py` and `tools/benchmark_scalability.py` remain the
encoder/trainer comparison harnesses. Their `tracemalloc` columns are
instrumented and must not be compared with normal timed throughput. See
`SCALABILITY_RESULTS.csv` and `TOKENIZER_PERFORMANCE.csv` for those historical
runs.

## Limitations

* Single host, single process per phase; no distributed measurements.
* Windows filesystem cache and antivirus activity can affect write timings.
* The 512 MiB storage run is one synthetic document-size distribution.
* Benchmark CSVs record observed values; they are not guarantees for other
  hardware or filesystems.
