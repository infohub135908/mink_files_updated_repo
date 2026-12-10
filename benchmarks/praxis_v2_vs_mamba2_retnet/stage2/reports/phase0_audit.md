# Stage 2 Phase 0 — Repository and Environment Audit

**Date:** 2026-12-10  
**Branch:** `stage2_fair_comparison` (created from Stage 1 baseline `architecture_network_files` @ `90a8e90`)  
**Repository:** https://github.com/infohub135908/mink_files_updated_repo

---

## 0.1 Git state (verified)

| Item | Value |
|---|---|
| Current branch | `stage2_fair_comparison` |
| Current commit | `90a8e90` (Stage 1 baseline) |
| Remote URL | https://github.com/infohub135908/mink_files_updated_repo |
| Remote branch tracked | `origin/architecture_network_files` |
| Working tree | Clean |
| Stage 1 branch | `architecture_network_files` @ `90a8e90` |
| Stage 1 commit message | "Stage 1: PRAXIS v2 vs Mamba-2 vs RetNet implementation recovery and correctness validation" |

Stage 1 baseline located and verified. Working tree clean. No Stage 1 files disturbed.

---

## 0.2 Stage 1 evidence inventory

Stage 1 benchmark directory (intact, read-only reference):

`D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet\`

Also mirrored on the `architecture_network_files` GitHub branch (49 files).

Stage 1 results:
- PASS: 22, FAIL: 0, UNSUPPORTED: 1, Total: 23
- All 23 tests executed cleanly without warnings.

Stage 1 parameter counts:
- PRAXIS v2: 3,056 (complete model)
- Mamba-2: 2,140 (architecture core)
- RetNet: 1,280 (architecture core)

**Stage 1 testing-level mismatch confirmed:** PRAXIS v2 was tested as a complete language model; Mamba-2 and RetNet were tested as architecture cores (mixer block / retention core). This is the mismatch Track A and Track B must correct.

---

## 0.3 Source identity verification (hashes)

| Source file | SHA-256 | Matches Stage 1? |
|---|---|---|
| `…\phase_ix\src\praxis_v2.py` | `F2F88BDED4DA5DB4DA8608D707181BEE507B1F03DBBF66CD1340B48367977951` | YES |
| upstream `mamba2_simple.py` | `D8B07DABD04264EF8E3EE524E88F908EDF5441428DEF2E118286037820CCCF8D` | YES |
| upstream `ssd_minimal.py` | `0EC7A4FB1D57E249B28C9524EAEC5213132721A5AEDF5093FDCD894212FA7702` | YES |
| upstream `multiscale_retention.py` | `C0ADCB042BDEDAE362A1B8C5CFB2BB3164B1B605F31A73EEDF79A09C0909DE6F` | YES |

PRAXIS v2 (frozen): `F2F88BDE…` — unchanged since Stage 1.
Mamba-2 upstream commit: `e9594ce1c732d97440f0332fdc43170a2294dbfa`.
TorchScale upstream commit: `4d1e0e82e5adf86dd424f1463192635b73fc8efc`.

Source identity established. Gate PASSED.

---

## 0.4 Environment audit (rechecked)

| Item | Value |
|---|---|
| OS | Windows 11 |
| CPU | Intel Core i7-10700 (8 physical / 16 logical) |
| Total RAM | 7.75 GB |
| Available RAM | 1.87 GB (75% memory load) |
| Python | 3.14.6 |
| PyTorch | 2.14.0+cpu |
| CUDA | False (unavailable) |
| HIP | Unavailable |
| Torch CPU threads | 8 |
| fairscale | NOT available |
| causal_conv1d | NOT available |
| triton | NOT available |
| einops | 0.8.2 (available) |

All Stage 1 limitations persist:
- Mamba-2 official module unimportable (Triton/causal_conv1d absent) → CPU mathematical reference required.
- RetNet full decoder blocked (fairscale absent).
- RAM is tight (1.87 GB available at time of check) → conservative batch/sequence sizes required, sequential execution.

Gate: environment sufficient for small-scale experiments. Memory is the binding constraint.

---

## 0.5 Gate decision

**Phase 0 gate: PASSED.**

- Stage 1 evidence located and intact. ✓
- Source identity established (all hashes match). ✓
- Environment rechecked (CPU-only, 7.75 GB RAM, fairscale absent). ✓
- New branch `stage2_fair_comparison` created from Stage 1 baseline `90a8e90`. ✓

Proceed to Phase 1.

---

## 0.6 Stage 2 directory created

`benchmarks/praxis_v2_vs_mamba2_retnet/stage2/`

Subdirectories:
- `common/` (shared interface, parameter counter, configs, manifests, reports, logs)
- `track_a/` (architecture-core competition)
- `track_b/` (complete language model competition)
- `reports/`, `manifests/`, `raw_results/logs/`, `correctness_tests/`

No Stage 1 files modified.
