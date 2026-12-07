# Audit Test Inventory

All 28 automated pytest checks across 7 structured test suites in `tests/`:

| Suite | File | Test Name | Coverage |
|---|---|---|---|
| **A/E (Unit)** | `tests/unit/test_basic_correctness.py` | `test_parameter_counts_and_config_validation` | Exact param counts (`37,752`, `41,083,906`, `313,248,660`), tied embedding count (`1`), config validation |
| **A/E (Unit)** | `tests/unit/test_basic_correctness.py` | `test_forward_backward_and_optimizer_step` | Shapes, finiteness, loss, full parameter gradients, AdamW update |
| **A/E (Unit)** | `tests/unit/test_basic_correctness.py` | `test_chunk_vs_sequential_kram_equivalence` | Forward and gradient equivalence (`chunk_kram` vs `sequential_kram`) |
| **A/E (Unit)** | `tests/unit/test_basic_correctness.py` | `test_sdpa_vs_math_parity_and_flash_fail_closed` | SDPA vs math parity; fail-closed `RuntimeError` when `flash_attn` absent |
| **A/E (Unit)** | `tests/unit/test_basic_correctness.py` | `test_chunked_loss_matches_standard` | Vocab-chunked cross-entropy loss & grad equivalence vs full logits |
| **A/E (Unit)** | `tests/unit/test_basic_correctness.py` | `test_defensive_token_validation` | Rejects float, bad rank, negative, `>= vocab`, `> max_context` before indexing |
| **A/E (Unit)** | `tests/unit/test_basic_correctness.py` | `test_batch_independence_across_sizes_and_lengths` | Sample-0 invariance across batch perturbations and sequence lengths |
| **A/E (Unit)** | `tests/unit/test_basic_correctness.py` | `test_checkpoint_save_sha256_and_restore_parity` | Checkpoint save, SHA-256 verification, corruption rejection, exact restore |
| **A/E (Unit)** | `tests/unit/test_basic_correctness.py` | `test_mink_tokenizer_adapter_readonly` | Read-only integration with MINK `ByteBPETokenizer` (`v512`), round-trip encode/decode |
| **B (Causality)** | `tests/causality/test_strict_causality.py` | `test_future_token_perturbation_all_lengths[16,32,64,128,256]` | Future-token suffix perturbations across 5 sequence lengths |
| **B (Causality)** | `tests/causality/test_strict_causality.py` | `test_chunked_streaming_equivalence_and_chunk_causality` | Irregular chunked streaming `(17,15,32)` == full pass; future chunk perturbation isolation |
| **C (Memory)** | `tests/memory/test_memory_integrity.py` | `test_kram_write_read_overwrite_and_saturation` | Orthogonal key read/write, delta overwrite, bounded norm under `T=256 >> dh=8` saturation |
| **C (Memory)** | `tests/memory/test_memory_integrity.py` | `test_memory_independence_reset_and_serialization` | Batch state independence, state reset, mid-sequence state cloning & disk serialization |
| **D (Retrieval)** | `tests/retrieval/test_synthetic_retrieval.py` | `test_retrieval_task_generators_and_praxis_forward_backward` | 10 randomized protocols: delayed copy, variable-delay copy, assoc, multi-KV, distractors=32, distance=90, repeated, collision, once-only, code-path copy |
| **F (Numerical)** | `tests/numerical/test_numerical_stability.py` | `test_multi_seed_stability_8_layers[0,1,2]` | 8-layer (`d=48`) 40-step training stability across 3 seeds |
| **F (Numerical)** | `tests/numerical/test_numerical_stability.py` | `test_bfloat16_cpu_forward_backward_stability` | CPU `bfloat16` forward/backward finite gradients & outputs |
| **G (Learning)** | `tests/learning/test_learning_gates.py` | `test_overfit_tiny_fixed_dataset` | Tiny dataset overfit (`<0.25` loss and `<10%` of initial loss) |
| **G (Learning)** | `tests/learning/test_learning_gates.py` | `test_learns_delayed_copy_and_associative_retrieval_and_collision` | Delayed copy `>=98%` and held-out `unique_associative` `>=95%` |
| **G (Learning)** | `tests/learning/test_learning_gates.py` | `test_mink_tokenized_technical_lm_learns_and_generalizes` | Held-out MINK-tokenized technical text validation loss drops `>0.5` nats |
| **Regression** | `tests/regression/test_regression.py` | `test_qk_norm_has_learnable_logit_scale_above_one` | Guards against unscaled `QK-RMSNorm` softmax flattening |
| **Regression** | `tests/regression/test_regression.py` | `test_shared_kv_block_rejects_missing_shared_kv` | Guards against invoking KV-shared anchor without preceding KV |
| **Regression** | `tests/regression/test_regression.py` | `test_key_ctx_streaming_boundary_matches_full_sequence` | Guards against `LowRankKeyContext` token-by-token boundary leak |
