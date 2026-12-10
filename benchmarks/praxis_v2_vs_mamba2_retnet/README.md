# MINK AI — PRAXIS v2 vs Mamba-2 vs RetNet (Stage 1)

Stage 1: **Implementation Recovery and Correctness Validation**.

This benchmark establishes genuine, executable, mathematically correct CPU
implementations of PRAXIS v2, Mamba-2, and RetNet, and verifies their
correctness before any performance or capability comparison begins.

**No winner is declared. No performance ranking is produced in Stage 1.**

## Directory layout

```
README.md
benchmark_config.yaml
stage0_audit_record.md          (preserved Stage 0 findings)
stage1_implementation_report.md (this stage's full report)
reports/stage1_summary.md       (concise PASS/FAIL/BLOCKED matrix)
manifests/
  implementation_manifest.json
  source_dependency_manifest.json
  source_hashes.json            (SHA-256 of every source file)
  environment.json
adapters/
  praxis_v2_adapter.py          (wraps frozen PRAXIS v2; isolates sys.path)
  mamba2_cpu_reference.py       (Mamba2CPUReference: pure-PyTorch CPU port)
  retnet_adapter.py             (wraps official TorchScale MultiScaleRetention)
  common_interface.py           (unified benchmark interface)
correctness/
  test_praxis.py, test_mamba2.py, test_retnet.py
  test_causality.py, test_gradients.py, test_state.py, test_equivalence.py
  __init__.py, test_runner.py
raw_results/
  correctness/                  (JSONL per test + summary.json)
  logs/
    run_all_tests.py            (master test runner)
    parameter_accounting.py
    test_interfaces.py
reports/
  stage1_summary.md
```

## Architecture under test (and testing level)

| Architecture | Version | Source | Testing level |
|---|---|---|---|
| PRAXIS v2 | phase_ix (frozen) | `D:\mink_research\mink_prism_total_redesign_20261207\phase_ix\src\praxis_v2.py` | complete model |
| Mamba-2 | CPU reference (mathematical port) | upstream/mamba commit `e9594ce…` | architecture core (mixer block) |
| RetNet | TorchScale retention core | upstream/torchscale commit `4d1e0e8…` | architecture core (retention core) |

**Level discipline (Section 8):** a retention core / mixer block is never
compared against a complete language model and described as a complete-model
comparison. PRAXIS v2 is a complete model; Mamba-2 and RetNet are architecture
cores. Parameter counts and results are reported separately per level.

## Key honesty rules applied

- Frozen original sources are NEVER modified.
- The Mamba-2 CPU reference is explicitly labelled a reference; it never
  represents optimized GPU Mamba-2 performance.
- The RetNet full decoder is BLOCKED (fairscale absent); only the retention
  core is tested. No substitute decoder is used.
- Mamba-2 incremental-state API is honestly UNSUPPORTED in this reference.
- RetNet chunkwise mode is an approximation: it equals parallel exactly only
  when `chunk_size == sequence_length`; this is reported, not hidden.
- All results run locally on CPU (8 GB RAM). No cloud/accelerator.

## How to reproduce

Prerequisites (already present in this environment):
- Python 3.14.6, PyTorch 2.14.0+cpu, einops 0.8.2.

Run the full correctness suite:

```
cd D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet
python raw_results/logs/run_all_tests.py
```

This writes per-test JSONL results and `raw_results/correctness/summary.json`,
plus the consolidated PASS/FAIL/BLOCKED matrix.

Run parameter accounting:

```
python raw_results/logs/parameter_accounting.py
```

## Stage 1 result

See `reports/stage1_summary.md` and `stage1_implementation_report.md` for the
final PASS/FAIL/BLOCKED matrix and the recommendation on readiness for Stage 2.

## Source preservation

Frozen sources (PRAXIS v2 + Anchor/KRAM primitives, upstream Mamba-2,
upstream TorchScale) are referenced in place and never modified. All benchmark
code lives in this directory under `adapters/`, `correctness/`, `manifests/`,
and `reports/`.
