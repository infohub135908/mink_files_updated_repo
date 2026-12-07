# Failure Log & Root-Cause Resolutions

All test failures observed during the mission are preserved here without deletion, alongside root causes, fixes, and regression verification.

---

## Failure #1 — Phase II Initial Bake-Off (`task-77` / `task-90`)
- **Symptom:** `prism_classic` (1.8%), `ms_psn` (2.3%), `ccsa` (2.1%), and initial `prism_x` (1.8%) failed `delayed_copy` at chance (~1.7%), and `gqa_control` scored only `12.5%–14.1%` on `unique_associative`. Also `prism_classic` took ~49s per tiny run due to sequential slot loop.
- **Root Causes Identified:**
  1. Unscaled `QK-RMSNorm` capped dot products at $\sqrt{d_h} = 2.83$, preventing sharp softmax attention.
  2. `out_gate = sigmoid(0) = 0.5` attenuated signal flow on early gradient updates.
  3. Placing only 1 `AnchorGQA` at layer 3 after 3 `KRAM` layers lost exact token-position sharpness (`kram3+anchor1`).
  4. `CausalShortConv` (depthwise) kept channels isolated, failing to collapse 2-hop induction into 1-hop binding.
- **Fixes Applied:**
  - Added learnable per-head `logit_scale` initialized at `1.2` (`exp(1.2) = 3.32`) to scaled `QK-RMSNorm`.
  - Replaced `CausalShortConv` with strictly causal cross-channel `LowRankKeyContext` (`u_{t-1}` projected into `Q` and `K` only).
  - Replaced single final anchor with paired `[KRAM, Anchor(KV), Anchor(SharedKV), KRAM]` macro-block.
- **Regression Tests Added:** `tests/regression/test_regression.py` (`test_qk_norm_has_learnable_logit_scale_above_one`, `test_key_ctx_streaming_boundary_matches_full_sequence`).

---

## Failure #2 — First Full Pytest Run (`task-173`: 4 failed, 24 passed in 52.96s)

Original failure summary preserved verbatim:
```text
FAILED tests/learning/test_learning_gates.py::test_mink_tokenized_technical_lm_learns_and_generalizes
FAILED tests/numerical/test_numerical_stability.py::test_bfloat16_cpu_forward_backward_stability
FAILED tests/retrieval/test_synthetic_retrieval.py::test_retrieval_task_generators_and_praxis_forward_backward
FAILED tests/unit/test_basic_correctness.py::test_mink_tokenizer_adapter_readonly
```

### Root Causes & Fixes:
1. **`NotImplementedError: "triangular_solve_cpu" not implemented for 'BFloat16'`** (`src/operations/kram_ops.py:185`):
   - `torch.linalg.solve_triangular` on CPU does not accept `bfloat16`, and BF16 unitriangular solves over `C=64` would also lose mantissa precision.
   - **Fix:** Cast `l_sys` and right-hand sides (`v_c * beta`, `kb * g_exp`) to `torch.float32` for `solve_triangular`, then cast `u_mat, w_mat` back to `q.dtype`.
   - **Regression:** Verified via `test_bfloat16_cpu_forward_backward_stability` and `test_chunk_vs_sequential_kram_equivalence`.
2. **`TypeError: 'Encoding' object is not iterable`** (`src/utilities/tokenizer_adapter.py:46`):
   - `mink_tokenizer.ByteBPETokenizer.encode(text)` returns an `Encoding` object whose integer token sequence is `.ids`.
   - **Fix:** Read `enc.ids` (falling back to `list(enc)` if a sequence is returned).
3. **`ValueError: expected sequence of length 8 at dim 1 (got 12)`** (`tests/retrieval/test_synthetic_retrieval.py:41`):
   - `variable_delay_copy_batch` varied `span` per row inside a single batch tensor without padding `positions`/`answers`.
   - **Fix:** Pad `positions`/`answers` cleanly with `ignore_index=-100` (or vary `span` cleanly with masked loss) so variable-delay sequences pack into a valid `[B, T]` batch tensor.

---

## Failure #3 — Second Pytest Run (`task-188`: 1 failed, 27 passed in 47.33s)

- **Symptom:** `test_mink_tokenized_technical_lm_learns_and_generalizes` failed `assert 1295 > 2000`.
- **Root Cause:** `technical_fixture.jsonl` alone only encoded to 1,295 tokens under `byte_bpe_synthetic_v512.json`; `load_mink_technical_texts` had not yet appended MINK's permissive local licensed source files (`.py`, `.go`, `.rs`, `.js` in `tokenizer/corpus/licensed/`).
- **Fix:** Extended `load_mink_technical_texts` (read-only) to include permissive `.py/.go/.rs/.js` files from `tokenizer/corpus/licensed/` (excluding GPL `.c`).

