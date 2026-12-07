# Phase IX Automated Test Inventory

Total automated pytest checks preserving Phase VIII untouched and extending verification to Phase IX refinements: **44 checks** (`28` Phase VIII baseline tests + `16` Phase IX stress/parity/contract tests).

---

## 1. Frozen Phase VIII Regression Baseline (`tests/`, 28 tests — 28/28 PASS in `phase_ix/experiments/logs/baseline_phase8_pytest.log`)

| Suite | File | Test Name | Coverage |
|---|---|---|---|
| **Unit** | `tests/unit/test_basic_correctness.py` | `test_parameter_counts_and_config_validation` | `37,752` / `41,083,906` / `313,248,660` exact param counts & config validation |
| **Unit** | `tests/unit/test_basic_correctness.py` | `test_forward_backward_and_optimizer_step` | Shapes, finiteness, loss, full gradients, AdamW update |
| **Unit** | `tests/unit/test_basic_correctness.py` | `test_chunk_vs_sequential_kram_equivalence` | Forward and gradient parity (`chunk_kram` vs `sequential_kram`) |
| **Unit** | `tests/unit/test_basic_correctness.py` | `test_sdpa_vs_math_parity_and_flash_fail_closed` | SDPA vs math parity; fail-closed `RuntimeError` without `flash_attn` |
| **Unit** | `tests/unit/test_basic_correctness.py` | `test_chunked_loss_matches_standard` | Vocab-chunked cross-entropy parity |
| **Unit** | `tests/unit/test_basic_correctness.py` | `test_defensive_token_validation` | Rejects bad rank, float dtype, negative IDs, `>= vocab`, `> max_context` |
| **Unit** | `tests/unit/test_basic_correctness.py` | `test_batch_independence_across_sizes_and_lengths` | Sample-0 batch/length independence |
| **Unit** | `tests/unit/test_basic_correctness.py` | `test_checkpoint_save_sha256_and_restore_parity` | SHA-256 checkpoint save/verify/corruption-reject/restore |
| **Unit** | `tests/unit/test_basic_correctness.py` | `test_mink_tokenizer_adapter_readonly` | Read-only MINK `ByteBPETokenizer` (`v512`) round-trip |
| **Causality** | `tests/causality/test_strict_causality.py` | `test_future_token_perturbation_all_lengths[16..256]` (5 cases) | Future-token suffix perturbations across 5 sequence lengths |
| **Causality** | `tests/causality/test_strict_causality.py` | `test_chunked_streaming_equivalence_and_chunk_causality` | Irregular chunked streaming parity + chunk suffix isolation |
| **Memory** | `tests/memory/test_memory_integrity.py` | `test_kram_write_read_overwrite_and_saturation` | Orthogonal key read/write, delta overwrite, `T=256 >> dh=8` stability |
| **Memory** | `tests/memory/test_memory_integrity.py` | `test_memory_independence_reset_and_serialization` | Batch independence, state reset, state serialization |
| **Retrieval** | `tests/retrieval/test_synthetic_retrieval.py` | `test_retrieval_task_generators_and_praxis_forward_backward` | 10 randomized retrieval protocols |
| **Numerical** | `tests/numerical/test_numerical_stability.py` | `test_multi_seed_stability_8_layers[0,1,2]` (3 cases) | 8-layer multi-seed stability |
| **Numerical** | `tests/numerical/test_numerical_stability.py` | `test_bfloat16_cpu_forward_backward_stability` | CPU BF16 finite outputs and gradients |
| **Learning** | `tests/learning/test_learning_gates.py` | `test_overfit_tiny_fixed_dataset` | Overfit convergence gate |
| **Learning** | `tests/learning/test_learning_gates.py` | `test_learns_delayed_copy_and_associative_retrieval_and_collision` | Delayed copy `>=98%`, associative `>=95%` |
| **Learning** | `tests/learning/test_learning_gates.py` | `test_mink_tokenized_technical_lm_learns_and_generalizes` | Held-out MINK-tokenized LM validation loss drop `>0.5` nats |
| **Regression** | `tests/regression/test_regression.py` | `test_qk_norm_has_learnable_logit_scale_above_one` | Guards scaled `QK-RMSNorm` |
| **Regression** | `tests/regression/test_regression.py` | `test_shared_kv_block_rejects_missing_shared_kv` | Guards `SharedKV` dependency contract |
| **Regression** | `tests/regression/test_regression.py` | `test_key_ctx_streaming_boundary_matches_full_sequence` | Guards `LowRankKeyContext` streaming parity |

---

## 2. Phase IX Comprehensive Verification Suite (`phase_ix/tests/test_phase_ix_comprehensive.py`, 16 tests)

| Category | Test Name | Coverage |
|---|---|---|
| **Causality** | `test_v2_strict_causality_under_future_perturbations[schedule0,schedule1]` (2 cases) | Future-token perturbation zero-leakage for both `V1` and `Anchor0 (V2)` schedules |
| **Streaming** | `test_v2_streaming_chunk_parity[splits0..splits4]` (5 cases) | Equal `[32]*4`, irregular `[17,15,29,35]`, 1-token `[1]*24`, large-to-small, small-to-large |
| **Math/Grad/BF16** | `test_kram_wy_vs_sequential_grad_and_bf16[33-8-8,97-16-16,129-32-32]` (3 cases) | Exact non-aligned WY vs sequential forward & autograd parity + finite BF16 execution |
| **Distractor Guard** | `test_kram_v2_initial_residual_bounded` | Verifies `KRAMBlockV2` per-head `o_norm` + `out_gate` + `res_scale` bounded delta norm at init |
| **Defensive** | `test_v2_defensive_token_checks` | Rejects `> max_context`, `>= vocab`, `< 0`, 1D tensor, float tensor |
| **Reasoning Tasks** | `test_phase9c_reasoning_generators_integrity` | Verifies disjoint pools, target positions, and shapes across 2-hop, 3-hop, conditional, temporal override, variable order |
| **Corpus Integrity** | `test_mink_domain_splits_zero_leakage` | Verifies `>50K` non-GPL train tokens, unseen Rust OOD holdout, excludes GPL `commit.c` |
| **Macro Parameter** | `test_meta_device_macro_313m_parameter_match` | Meta-device verification of `313M` and `41M` parameter match within `0.2%` of GQA |
| **AMD Fail-Closed** | `test_amd_smoke_test_fails_closed_on_cpu` | Subprocess verification that `praxis_amd_smoke_test.py` stops with `BLOCKED:` on CPU |
