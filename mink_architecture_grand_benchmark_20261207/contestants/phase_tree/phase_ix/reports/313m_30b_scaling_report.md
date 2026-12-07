# Phase IX-R: 313M Model & 6B–40B Token Budget Analytical Scaling Report

**Source Configs & Code:** [`praxis_v2_313m.json`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/configs/praxis_v2_313m.json), [`praxis_v2_41m_pilot.json`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/configs/praxis_v2_41m_pilot.json), [`profiling.py`](file:///D:/mink_research/mink_prism_total_redesign_20261207/src/utilities/profiling.py)  
**Data Source:** [`phase9r_macro_313m_analytical.csv`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/experiments/results/phase9r_macro_313m_analytical.csv)

> [!IMPORTANT]
> **CPU Execution Boundary & Analytical Tagging:** Parameter counts are **verified by PyTorch `meta`-device instantiation**. Macro FLOPs (`MFLOPs/tok`, `ZFLOPs`), KV-cache sizes, and MI300X training time ranges are **analytical engineering projections**, NOT empirically benchmarked on AMD MI300X or 313M training runs locally (`8 GB` CPU-only constraint).

---

## 1. Verified Parameter Match (`meta`-Device Structural Counts)

| Scale | Architecture | `V` | `d` | `L` | `H_q / H_kv` | `FFN` | `r` | Exact Total Params | Non-Embedding Body Params | Diff vs Control |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `41M_pilot` | `GQA+RoPE` Control | `48,000` | `512` | `8` | `8 / 2` | `1,024` | `—` | `41,103,872` | `16,527,872` | `0.000%` |
| `41M_pilot` | `PRAXIS-V1` Config | `48,000` | `512` | `8` | `8 / 2` | `752` | `64` | `41,083,906` | `16,507,906` | `-0.049%` |
| `41M_pilot` | `PRAXIS-V2` (`praxis_v2_41m_pilot.json`) | `48,000` | `512` | `8` | `8 / 2` | `752` | `64` | `41,102,626` | `16,526,626` | **`-0.003%`** |
| `313M_target` | `GQA+RoPE` Control | `48,000` | `1,024` | `24` | `16 / 4` | `2,816` | `—` | `313,467,904` | `264,315,904` | `0.000%` |
| `313M_target` | `PRAXIS-V1` Config | `48,000` | `1,024` | `24` | `16 / 4` | `2,400` | `128` | `313,248,660` | `264,096,660` | `-0.070%` |
| `313M_target` | `PRAXIS-V2` (`praxis_v2_313m.json`) | `48,000` | `1,024` | `24` | `16 / 4` | `2,400` | `128` | `313,458,516` | `264,306,516` | **`-0.003%`** |

*(Wait: note that `phase9r_macro_313m_analytical.csv` computed analytical FLOPs using `praxis_41m_pilot_config` / `praxis_313m_config`; V2 adds only per-head `o_norm`, `out_gate`, `res_scale`, and `qk_norm` biases totaling `+18.7K` params at 41M and `+210K` params at 313M, `< 0.1%` FLOP difference.)*

---

## 2. Analytical FLOPs/Token & Compute Budgets Across `6B–40B` Tokens (`phase9r_macro_313m_analytical.csv`)

Using exact $2 \times \text{MAC}$ forward formulas and $3 \times \text{Fwd}$ total training (`fwd + 2*fwd bwd`) FLOPs (no gradient checkpointing):

### 313M Target Scale (`gqa_params = 313,467,904`, `praxis_params = 313,248,660`)

| `seq_len` (`T`) | `GQA` Fwd MFLOPs/tok | `PRAXIS` Fwd MFLOPs/tok | Analytical FLOP Savings | `6B` PRAXIS (ZFLOPs) | `15B` PRAXIS (ZFLOPs) | **`30B` GQA vs PRAXIS (ZFLOPs)** | `40B` PRAXIS (ZFLOPs) |
|---:|---:|---:|---:|---:|---:|---|---:|
| `2,048` | `727.50` | `680.17` | **`6.51%`** | `0.01224` | `0.03061` | `0.06547` vs **`0.06121`** | `0.08162` |
| `4,096` | `828.16` | `730.50` | **`11.79%`** | `0.01315` | `0.03287` | `0.07453` vs **`0.06574`** | `0.08766` |
| `8,192` | `1029.49` | `831.16` | **`19.26%`** | `0.01496` | `0.03740` | `0.09265` vs **`0.07480`** | `0.09974` |
| `16,384` | `1432.14` | `1032.49` | **`27.91%`** | `0.01858` | `0.04646` | `0.12889` vs **`0.09292`** | `0.12390` |

- **Critical Insight on `30B` Tokens at `T=8192` (`max_context` of `313M`):** `PRAXIS` reduces `30B`-token training FLOPs from `0.09265` ZFLOPs to `0.07480` ZFLOPs (**`-19.26%` compute**). Equivalently, for the exact compute of training `GQA` to `30B` tokens at `T=16,384` (`0.12889` ZFLOPs), `PRAXIS` can train past **`40B` tokens** (`0.12390` ZFLOPs)!
- **Reconciling Short vs Long Context Overhead (`Phase IX-E/J` Warning):** At `T <= 1024`, the small analytical FLOP gap (`~3.9–6.5%` at `T=2048`) is easily overwhelmed on CPU (and likely on un-fused PyTorch GPU kernels) by eager KRAM triangular-solve dispatch overhead (`53.1 ms` vs `32.5 ms` at `T=256`). Hardware speedups on `MI300X` therefore **depend directly on fusing `chunk_kram` in Triton/HIP and using FlashAttention for the 12 Anchor layers**.

---

## 3. Analytical Memory, KV Cache, Optimizer State & Token-Ratio Analysis

### 3.1 Inference KV-Cache Footprint (`313M`, BF16, Batch = 1)
- **`GQA-313M`:** All `24` layers allocate KV caches (`h_kv=4, d_h=64`): `24 * 2 * 256 * 2 B = 24,576 B/token` (`24.0 KiB/tok`). At `T=8,192`: **`192.0 MiB`**. At `T=16,384`: **`384.0 MiB`**.
- **`PRAXIS-V2-313M`:** Only **`6` of `24` layers** (`Anchor-KV`) allocate KV caches (`6` `Anchor-SharedKV` reuse them; `12` `KRAM` blocks use constant recurrent state):
  - Linear KV cost: `6 * 2 * 256 * 2 B = 6,144 B/token` (**`4.0×` / `75.0%` reduction**: **`48.0 MiB`** at `T=8,192`, **`96.0 MiB`** at `T=16,384`).
  - Constant KRAM `S_t` state (`12` layers × `16` heads × `64×64` FP32/BF16): `3.00 MiB` (`FP32`) or `1.50 MiB` (`BF16`) + `48 KiB` (`LowRankKeyContext` `prev_u`).

### 3.2 Training Memory (`AdamW` Mixed-Precision BF16 + FP32 Master/Moments, Static State)
At `P = 313,458,516` parameters:
- BF16 weights (`2B`): `0.627 GB` | BF16 gradients (`2B`): `0.627 GB` | FP32 master weights (`4B`): `1.254 GB` | FP32 `m + v` AdamW states (`8B`): `2.508 GB`.
- **Total static parameter + optimizer memory:** **`5.02 GB`** — leaving **`>185 GB`** of MI300X `192 GB` HBM3 free for large microbatches (`B >= 32` at `T=8192`)! Even **FP8/8-bit optimizer** isn't capacity-required on MI300X unless maximizing batch size beyond activation fit.

### 3.3 Chinchilla / Token-to-Body-Parameter Ratio & `15B–30B–40B` Path
Using verified `non-embedding body parameters = 264.3M` (`total = 313.5M`):
- **Chinchilla `20 tok/param`:** `~6.27B` total tokens (`5.29B` vs body) — severely undertrained for downstream reasoning capacity.
- **`15B` tokens:** `~47.9 tok/total-param` (`56.8 tok/body-param`).
- **`30B` tokens (Primary Objective):** `~95.7 tok/total-param` (`113.5 tok/body-param`) — squarely in the modern compute-optimal overtraining regime for edge/small `300M` deployment (`0.0657 ZFLOPs` at `T=4096`, `0.0748 ZFLOPs` at `T=8192`).
- **`40B` tokens:** `~127.6 tok/total-param` (`151.3 tok/body-param`, `0.0877 ZFLOPs` at `T=4096`).

### 3.4 Theoretical AMD Instinct MI300X Wall-Clock Estimate (`ANALYTICAL ONLY — UNVERIFIED ON HARDWARE`)
Assuming peak BF16 matrix throughput `1,307 TFLOP/s` on 1× MI300X and realistic effective utilization **if fused Triton/CK KRAM + FlashAttention kernels achieve `30%–45%` MFU** (`392–588 effective TFLOP/s`):
- **`313M × 30B` tokens at `T=4096` (`0.06574 ZFLOPs` = `6.574 × 10^19` FLOPs):**
  - On `1× MI300X` (`30%–45%` MFU, unverified): `~31.0 – 46.6 hours`.
  - On `8× MI300X` (`85%` scaling efficiency, unverified): `~4.6 – 6.8 hours`.
- **Recommendation for `15B -> 30B -> 40B`:** Gate the `313M × 30B` run on (1) Triton/HIP KRAM kernel implementation (`1.5×–2.5×` speedup over eager PyTorch chunks), (2) a **`41M × 1B–3B` token MI300X validation pilot** verifying PRAXIS-V2 holds its `val_loss` advantage over `GQA+RoPE` at `d=512, L=8, V=48K`, and (3) a long-context **`T=4096 -> T=8192` progressive length schedule**.
