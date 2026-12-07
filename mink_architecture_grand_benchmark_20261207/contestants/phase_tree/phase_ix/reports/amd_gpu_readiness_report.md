# Phase IX-Q: AMD MI300X GPU Readiness & Hardware Gap Audit

> **Strict Epistemic Disclosure:** This research workstation has **no AMD GPU / no ROCm / no HIP runtime** (`OS: Windows 11`, `PyTorch 2.14.0+cpu`, `torch.cuda.is_available() == False`). **Zero GPU or MI300X kernels have been executed or benchmarked here.** Every local run used CPU `backend="math"`.

---

## 1. Local Baseline vs Approved Target Stack

| Component | Local Research Workstation (Observed) | Target AMD MI300X Stack (Documented Spec) | Status |
|---|---|---|---|
| **Device / ISA** | Intel Core i7-10700 (8C/16T CPU), 8 GB DDR4 | AMD Instinct MI300X (`gfx942`, 192 GB HBM3) | **BLOCKED LOCALLY** |
| **OS / Runtime** | Windows 11, `torch 2.14.0+cpu` | Linux container `rocm/primus:v26.2`, ROCm >= 7.0 | **BLOCKED LOCALLY** |
| **Anchor Attention** | `backend="math"` (SDPA parity-tested on CPU) | `backend="flash_attn"` (`flash_attn_func` on ROCm/CK) | **FAIL-CLOSED READY** |
| **KRAM (`chunk_kram`)** | Pure PyTorch WY chunk (`C=16..64`), FP32 `solve_triangular` | Fused Triton / Composable Kernel (`chunk_kram`) matching FP32 ref | **UNFUSED KERNEL / NEEDS PORT** |
| **FLA Upstream Ref** | None installed (`D:\code\mink` lacks FLA checkout) | `fla-org/flash-linear-attention` (`b967a5b...`), `flash-linear-attention[rocm]` | **PROPOSED / EXTERNAL** |

---

## 2. Fail-Closed GPU Guard Verification

1. `D:\code\mink\mink_final_validation\amd\amd_smoke_test.py` and `amd_full_model_smoke_test.py` (untouched upstream scripts) enforce explicit HIP + `flash_attn` failure checks.
2. Phase IX adds `phase_ix/scripts/praxis_amd_smoke_test.py` supporting both `praxis_v1` (`41,083,906` params) and `praxis_v2` (`41,102,626` params, `Anchor-KV -> Anchor-SharedKV -> KRAM -> KRAM`):
   - **Local Verification (`test_amd_smoke_test_fails_closed_on_cpu`):** Executed cleanly on CPU with `python -B phase_ix/scripts/praxis_amd_smoke_test.py --variant praxis_v2`; exited non-zero (`EXIT=1`) raising `RuntimeError: BLOCKED: requires a real AMD ROCm/HIP device...; no CPU or CUDA substitute is permitted.`

---

## 3. Architectural Readiness Analysis for MI300X Deployment

### 3.1 What Transfers Cleanly to MI300X
- **Macro-block `PRAXIS-V2` (`Anchor-KV -> Anchor-SharedKV -> KRAM -> KRAM`):**
  - `Anchor-KV` & `Anchor-SharedKV` use standard GQA+RoPE shapes `[B, T, Hq, dh]` / `[B, T, Hkv, dh]`, compatible with `flash_attn_func(..., softmax_scale=..., causal=True)`.
  - `QK-RMSNorm` (`RMSNorm(dh)`), `LowRankKeyContext` (1-token shift + rank-`r` GEMM), `Anchor` `v_res_lambda`, `SwiGLU`, and `KRAMBlockV2` per-head `o_norm` + sigmoid `out_gate` are pure Tensor-Core GEMMs and lightweight elementwise/reduction ops.
  - Because `PRAXIS-V2` keeps `d=1024, Hq=16, Hkv=4, dh=64` (even power-of-2 head dims) and `chunk_size=64` at `41M/313M`, tensor shapes align naturally with CDNA3 Matrix Core tile sizes.

### 3.2 Critical MI300X Engineering Hazards & Required Verification Gates
1. **Un-fused `torch.linalg.solve_triangular` Bottleneck on ROCm:**
   - Phase IX-J CPU bottleneck profiling + analytical review show `chunk_kram` executes batched `[B, H, N_c, C, C]` FP32 triangular solves (`C=64`) per KRAM layer (`12` KRAM layers at `313M`). Un-fused PyTorch `solve_triangular` on GPU launches many small synchronous/memory-bound kernels (`cuSOLVER`/`hipSOLVER` batched TRSM).
   - **Action before 30B run:** Implement or verify an editable Triton / FLA-style chunkwise WY `chunk_kram` kernel on MI300X (`rocm/primus:v26.2`) using block matrix forward-substitution / Triton shared-memory tiles, verified to `<1e-3` max absolute error against FP32 `sequential_kram`.
2. **`SharedKV` Autograd + `flash_attn_func` Backward Buffer Sharing:**
   - `Anchor-SharedKV` passes `shared_kv = (K^{(m)}, V^{(m)})` produced by `Anchor-KV` into a second `flash_attn_func` call. On ROCm, verify `flash_attn` backward accumulates `dK, dV` cleanly across both `Anchor` layers without unexpected HBM aliasing or shape stride failures.
3. **BF16 Numerical Drift Across `>10K` Steps:**
   - Local CPU BF16 checks (`test_kram_wy_vs_sequential_grad_and_bf16`, Phase VIII `test_bfloat16_cpu_forward_backward_stability`) confirm finite single-step BF16 execution via FP32 log-decay & TRSM casts. Long-run mixed-precision stability (`loss` spikes, `logit_scale.exp()` clamping, `v_res_lambda` growth) MUST be validated across `>=2,000` steps at `41M` on MI300X before launching `313M`.
4. **Vocab-Chunked Cross-Entropy (`chunk=4096`) at `V=48,000`:**
   - At `B=8, T=8192, V=48000`, naive FP32/BF16 logits + cross-entropy peak around `~18.9 GB` per step; chunking vocab projection cuts logits buffer to `~0.54 GB` (already unit-tested against full logits in `tests/unit/test_basic_correctness.py::test_chunked_loss_matches_standard`), enabling large micro-batches on MI300X's 192 GB HBM3.

---

## 4. Mandatory Sequential Validation Order Upon MI300X Allocation

1. Verify `torch.cuda.is_available()`, `torch.version.hip`, `gfx942` device detection, and ROCm PyTorch wheel inside `rocm/primus:v26.2`.
2. Run upstream `D:\code\mink\mink_final_validation\amd\amd_smoke_test.py --component gqa` and `--component kda` (confirming `flash_attn` & FLA Triton autotuning).
3. Run `D:\code\mink\mink_final_validation\amd\amd_full_model_smoke_test.py --batch-size 2 --sequence-length 2048` (`41.10M` GQA control baseline timing & peak HBM).
4. Run `phase_ix/scripts/praxis_amd_smoke_test.py --variant praxis_v2 --batch-size 2 --sequence-length 2048` (`41.10M` `PRAXIS-V2` matched comparison).
5. Benchmark `chunk_kram` un-fused PyTorch vs Triton chunked WY kernel parity (`<1e-3` BF16 error) and end-to-end MFU at `41M` and `313M` (`T=4096, 8192`) before approving any multi-billion-token run.
