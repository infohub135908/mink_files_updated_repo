# Phase IX Automated Test Results

**Execution Date:** `2026-12-07`  
**Environment:** Windows 11, Intel Core i7-10700 (8C/16T), ~8 GB RAM, CPU-only (`Python 3.14.6`, `PyTorch 2.14.0+cpu`, `pytest 9.2.0`)  
**Command:** `python -B -m pytest -p no:cacheprovider -v tests phase_ix/tests`  
**Full Output Log:** [`final_phase9_pytest.log`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/experiments/logs/final_phase9_pytest.log)

---

## Summary Result

- **Total Tests Collected:** `44` (`28` frozen Phase VIII tests + `16` Phase IX tests)
- **Passed:** **`44 / 44` (`100%`)**
- **Failed / Skipped / XFailed:** **`0`**
- **Wall-Clock Duration:** `80.74s` (`0:01:20`)
- **Warnings:** `1` third-party plugin deprecation warning (`anyio/pytest_plugin.py`); **zero warnings inside MINK/PRAXIS code**

---

## 1. Frozen Phase VIII Suite (`tests/`, `28/28 PASSED`)

All `28` frozen baseline tests pass without modification after every Phase IX addition:
- `tests/causality/test_strict_causality.py`: `6/6 PASSED` (`16, 32, 64, 128, 256` perturbation lengths + chunked streaming parity)
- `tests/learning/test_learning_gates.py`: `3/3 PASSED` (overfit gate, delayed copy/assoc/collision gate, MINK-tokenized technical LM generalization gate)
- `tests/memory/test_memory_integrity.py`: `2/2 PASSED` (write/read/overwrite/saturation + reset/serialization)
- `tests/numerical/test_numerical_stability.py`: `4/4 PASSED` (3-seed 8-layer stability + CPU BF16 fwd/bwd)
- `tests/regression/test_regression.py`: `3/3 PASSED` (`QK-Norm logit_scale > 1`, `SharedKV` contract, `LowRankKeyContext` streaming parity)
- `tests/retrieval/test_synthetic_retrieval.py`: `1/1 PASSED` (10 randomized retrieval generator/model checks)
- `tests/unit/test_basic_correctness.py`: `9/9 PASSED` (parameter counts, step parity, chunk vs sequential KRAM, SDPA vs math + fail-closed `flash_attn`, chunked CE loss, defensive token guards, batch independence, SHA-256 checkpoint round-trip, read-only MINK tokenizer adapter)

---

## 2. Phase IX Comprehensive Verification Suite (`phase_ix/tests/test_phase_ix_comprehensive.py`, `16/16 PASSED`)

- `test_v2_strict_causality_under_future_perturbations[schedule0..1]`: `2/2 PASSED` (`V1` & `V2` schedules)
- `test_v2_streaming_chunk_parity[splits0..4]`: `5/5 PASSED` (`[32,32,32]`, `[17,15,29,35]`, `[1]*24`, `[70,5,1,20]`, `[3,9,25,59]`)
- `test_kram_wy_vs_sequential_grad_and_bf16[33-8-8, 97-16-16, 129-32-32]`: `3/3 PASSED` (forward, state, autograd gradient parity + BF16 finiteness)
- `test_kram_v2_initial_residual_bounded`: `1/1 PASSED` (bounded initial KRAM-V2 residual ratio `< 2.0`)
- `test_v2_defensive_token_checks`: `1/1 PASSED` (`> max_context`, `>= vocab`, `< 0`, wrong rank, float tensor rejected)
- `test_phase9c_reasoning_generators_integrity`: `1/1 PASSED` (disjoint pools + exact target positions for `two_hop`, `three_hop`, `conditional`, `temporal_override`, `variable_order`)
- `test_mink_domain_splits_zero_leakage`: `1/1 PASSED` (`>50K` train, `>5K` unseen Rust OOD, excludes GPL `commit.c`)
- `test_meta_device_macro_313m_parameter_match`: `1/1 PASSED` (`41M` and `313M` exact match within `0.2%` of GQA)
- `test_amd_smoke_test_fails_closed_on_cpu`: `1/1 PASSED` (verifies `BLOCKED:` exit code `!= 0` on CPU-only machine)
