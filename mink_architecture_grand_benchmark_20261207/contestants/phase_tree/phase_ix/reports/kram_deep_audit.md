# Phase IX-F: KRAM Deep Mathematical & Empirical Audit

**Data Sources:**
- `phase_ix/experiments/results/phase9f_kram_wy_equivalence.csv` (`10` exact parity runs)
- `phase_ix/experiments/results/phase9f_kram_state_dynamics.csv` (`18` state-trajectory checkpoints across `T=256` random distractor steps)
- `phase_ix/experiments/results/phase9a_distractor_diagnosis.csv` & `phase9a_fix_comparison.csv` (training residual blowup diagnostics)

---

## 1. Mathematical & Algebraic Exactness (`phase9f_kram_wy_equivalence.csv`)

Evaluated `chunk_kram` against token-by-token `sequential_kram` across `2` seeds and `5` shapes/decay regimes:

| `(T, C, d_h, decay_bias)` | FP32 Fwd Max Diff (s0 / s1) | FP32 State Max Diff | FP32 Grad Max Diff | BF16 vs FP32 Fwd Diff | Pass |
|---|---:|---:|---:|---:|---|
| `(31, 8, 8, 0.0)` | `2.4e-7 / 2.4e-7` | `1.5e-7 / 1.2e-7` | `2.15e-6 / 2.62e-6` | `0.01332 / 0.00563` | **PASS** |
| `(64, 16, 16, 2.0)` | `3.0e-7 / 3.6e-7` | `2.4e-7 / 2.4e-7` | `4.77e-6 / 4.05e-6` | `0.00957 / 0.01211` | **PASS** |
| `(129, 32, 32, 4.0)` | `4.8e-7 / 4.8e-7` | `4.2e-7 / 4.8e-7` | `1.22e-5 / 7.63e-6` | `0.01358 / 0.01544` | **PASS** |
| `(257, 64, 16, -2.0)` | `2.03e-6 / 2.09e-6` | `2.0e-7 / 1.9e-7` | `7.04e-5 / 9.41e-5` | `0.01092 / 0.01156` | **PASS** |
| `(128, 32, 64, 3.0)` | `3.6e-7 / 3.6e-7` | `3.0e-7 / 3.0e-7` | `7.63e-6 / 1.91e-5` | `0.00892 / 0.01105` | **PASS** |

- **Critical FP32 Numerical Safeguards Verified:**
  1. `decay_mat` is exponentiated from cumulative FP32 `cumsum(log(alpha.clamp(min=1e-6)))`.
  2. Unitriangular system $(I + A_n) U_n = \beta_n V_n$ and $(I + A_n) W_n = (\beta_n e^{g_n}) \hat{K}_n$ solves in FP32 even when inputs are `bfloat16`, avoiding both CPU `NotImplementedError` and BF16 mantissa cancellation in backward substitution across `C=64`.
  3. Notice that even in the stiffest regime (`T=257, C=64, decay_bias=-2.0`, i.e. rapid exponential decay $\alpha \approx 0.12$ causing large dynamic range in $e^{g_n}$), FP32 max gradient discrepancy stays below **`1e-4`** (`9.41e-5`).

---

## 2. Internal State Stability vs Distractor Saturation (`phase9f_kram_state_dynamics.csv`)

Across `T=256` i.i.d. random Gaussian distractor tokens ($d_h=16, H=4$, unit-normalized $\hat{k}_t$):

| Regime | Step 1 `||S||_F` | Step 16 `||S||_F` | Step 64 `||S||_F` | Step 256 `||S||_F` | Step 256 `raw_out_norm` |
|---|---:|---:|---:|---:|---:|
| **`high_retention_high_write`** ($\alpha=0.98, \beta=0.7$) | `2.3630` | `8.2464` | `9.0484` | **`9.0743`** | `2.3232` |
| **`default_init`** ($\alpha=0.88, \beta=0.5$) | `1.8804` | `3.8421` | `3.8055` | **`4.0729`** | `0.8859` |
| **`fast_decay`** ($\alpha=0.50, \beta=0.5$) | `1.9240` | `2.2461` | `2.1939` | **`2.4511`** | `0.7289` |

- **Mathematical Verification:** Because $I - \beta_t \hat{k}_t \hat{k}_t^\top$ is contractive ($\sigma_{\max} \le 1$ when $\|\hat{k}_t\|_2 = 1, \beta_t \in (0,1)$), state Frobenius norms converge smoothly within `~32` steps (`2.45–9.07`) and **never diverge** at `T=256`.

---

## 3. Identified Failure Modes & Required Mitigations

1. **Pre-Anchor Layer-0 Smearing (Phase VIII Weakness):**
   - Although `||S_t||_F` itself never diverges mathematically, placing `KRAM` at Layer 0 ahead of `Anchor(KV)` under sparse terminal gradients caused AdamW to amplify `out_proj` + `FFN_0` residuals (`kram0_delta_ratio = 10.64–32.34` in `V1`, `2.45–5.66` in `v2_kram0_onorm_gate`), collapsing `distractor_heavy_20_20` (`34.55%` V1, `30.90%` `v2_kram0_onorm_gate`).
   - **Resolution (`PRAXIS-V2`):** Move `Anchor(KV) -> Anchor(SharedKV)` to the front of the macro-block (`Anchor-KV -> Anchor-SharedKV -> KRAM -> KRAM`), keeping KRAM per-head `o_norm` and `res_scale=0.25` (while Phase IX-I ablations evaluate whether `out_gate` can even be omitted safely).
2. **Exponential Forgetting Horizon (`decay.bias = 2.0 -> alpha ≈ 0.881`):**
   - Over `40` distractor tokens, $\alpha^{40} = 0.881^{40} \approx 0.0062$, erasing distant records from finite rank-$d_h$ KRAM memory. Thus **KRAM must act as a medium-horizon continuous associative residual filter while `Anchor-GQA` carries unbounded exact content retrieval**.
3. **Un-fused `solve_triangular` Latency Overhead:**
   - At tiny/medium CPU scales, batched `C×C` triangular solves + sequential Python chunk loop make `KRAM` slower per token than `math` GQA at short sequences (`T <= 256`), though linear $O(T C d_h)$ scaling overtakes quadratic $O(T^2 d)$ GQA by `T=1024`. GPU execution will require a fused Triton/CK kernel (`amd_gpu_readiness_report.md`).
