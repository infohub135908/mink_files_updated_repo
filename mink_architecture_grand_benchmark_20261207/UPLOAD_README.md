# Grand Benchmark Evidence Bundle

This directory is the complete isolated output of the 2026-12-07 MINK architecture grand-benchmark campaign.

Start with `FINAL_GRAND_BENCHMARK_REPORT.md`. The top-level JSON/CSV files form the machine-readable evidence ledger; `logs/` contains executed test logs; `integrity/` contains end-of-campaign source parity and result checksum records; and `benchmark_harness/finalize_benchmark.py` is the script used to generate the ledger/report.

`contestants/phase_tree/` is a cache-free isolated copy of the frozen local benchmark source tree used for the reproduction. It is included for traceability, not as a new architecture implementation. `__pycache__` and `.pytest_cache` content is intentionally excluded.

The final conclusion is scientifically inconclusive: no five-way winner was declared because Mamba-2 and RetNet were unavailable, the environment had no CUDA/HIP GPU, and no comparable five-contestant target-scale training campaign could be run.
