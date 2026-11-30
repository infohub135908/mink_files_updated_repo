# Executed experimental results

## Environment

Intel i7-10700 (8 cores/16 logical processors), 8.32 GB RAM, Intel UHD 630, Windows 11, Python 3.14.6, PyTorch 2.14.0+cpu; CPU-only. Tests use one thread, vocabulary 64, width 32, four mixer blocks, batch 8. Parameter counts: Transformer 63,840; delta 64,896; hybrid 64,368.

## Correctness

`tests/test_core.py` passed shapes, finite outputs, finite gradients, and exhaustive strict-future suffix perturbations for all three models at length 33. `tests/test_retrieval_protocol.py` passed randomized code-like payload construction. No streaming/decode implementation was tested.

## Delayed copy, length 32

| Model / run | Steps | Exact | Validation CE | CPU tok/s |
|---|---:|---:|---:|---:|
| Transformer, seed 0 | 1,000 | 0.9985 | 2.0044 | 24,305.7 |
| Hybrid, seed 0 | 1,000 | 0.9648 | 2.1234 | 5,404.9 |
| Transformer seeds 0/1/2 | 300 | .0195/.0205/.0234 | 4.120/4.111/4.127 | 21–25k |
| Delta seeds 0/1/2 | 300 | .0156/.0156/.0195 | 4.127/4.111/4.131 | 2.9–3.1k |
| Hybrid seeds 0/1/2 | 300 | .0166/.0205/.0176 | 4.130/4.109/4.125 | 5.0–5.4k |

Chance is 1/64=0.0156. The longer single-seed runs show that global attention restores copying in the hybrid, but there is no quality or CPU-throughput advantage over the Transformer.

## Associative retrieval, length 32, seed 0

After 1,000 steps, Transformer accuracy was .03125 (CE 3.2643), and hybrid .03125 (CE 3.2648). Both fail the randomized four-record task. This is a failed experiment; it blocks a claim of meaningful associative memory.

## Local task

Hybrid reached 1.000 exact and CE .000376 after 300 steps. This only confirms it can learn a trivial local rule.

Raw results: `benchmarks/quality_results.csv`, `benchmarks/longer_runs.csv`, and `benchmarks/scaling_estimates.csv`. Duplicate rows may appear in `quality_results.csv` because earlier commands completed after their console time slice; all values reported above identify their exact configuration.
