# Architecture Report — MINK-PRAXIS (PRISM-2)

## 1. Executive Summary
After a first-principles reassessment of MINK-PRISM and controlled empirical screening of five genuinely distinct architectural candidates against MINK's untouched `GQA+RoPE` control, we **discarded original PRISM's surprise-gated slot bank** (failed delayed copy at chance `1.76%` and ran `6.3×` slower due to unparallelizable slot addressing) and designed **MINK-PRAXIS** (*Predictive-Residual Associative & Cross-Layer Anchor Architecture*).

MINK-PRAXIS organizes every 4-layer macro-block as:
```text
[KRAM  -->  Anchor-GQA (KV-Producing)  -->  Anchor-GQA (KV-Shared)  -->  KRAM]
```
augmented with:
1. **Strictly Causal Low-Rank Key-Context Conditioning (`LowRankKeyContext`)** on $Q$ and $K$ (collapsing 2-hop induction into 1-hop binding);
2. **Exact Chunkwise-Parallel WY Key-Residual Associative Memory (`KRAM`)** using key-conditioned predictive residuals $e_t = v_t - (\alpha_t S_{t-1})^\top \hat{k}_t$;
3. **Cross-Layer KV-Shared Exact Anchor Pairs** (`Anchor(KV)` + `Anchor(SharedKV)`) with **Scaled `QK-RMSNorm`** and **Cross-Layer Anchor Value Residuals**.

## 2. Scale Configurations & Parameter Alignment

| Config | `vocab_size` | `d_model` | `layers` | `Hq / Hkv` | `ffn_hidden` | `ctx_rank` | Exact Params | Control Target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **MINK-PRAXIS 313M** | 48,000 | 1,024 | 24 (6×4) | 16 / 4 | 2,400 | 128 | **313,248,660** | 313,467,904 (`-0.070%`) |
| **MINK-PRAXIS 41M Pilot** | 48,000 | 512 | 8 (2×4) | 8 / 2 | 752 | 64 | **41,083,906** | 41,103,872 (`-0.049%`) |
| **MINK-PRAXIS Tiny (CPU)** | 64 | 32 | 4 (1×4) | 4 / 1 | 43 / 46 | 16 | **37,752** | 37,152 (`+1.61%`) |

## 3. Core Advantages & Measured Trade-offs
- **4× smaller decode KV cache (`6 KiB/tok` vs `24 KiB/tok` at 313M)** + `1.50 MiB` fixed KRAM state (`3.88×` smaller total state at $T=8192$).
- **2× fewer quadratic attention layers** (12/24 vs 24/24), yielding `-11.8%` fwd FLOPs/tok at $T=4096$, `-19.3%` at $T=8192$, and `-27.9%` at $T=16384$ (analytical estimates).
- **Eliminates GQA's associative retrieval weakness** (`100.0%` vs `8.3%` on `unique_associative`; `99.8%` vs `30.2%` on `collision`) and achieves `-0.494` nats lower validation loss on real MINK-tokenized technical text at matched tokens/FLOPs.
- **Unproven / Open Risks:** Custom fused Triton/CK kernel for `chunk_kram` on MI300X ROCm, BF16 multi-thousand-step training stability at 41M/300M scale, and 20-distractor single-token associative scaling (`distractor_heavy` remained low at 700 steps for both models at `d=32`).
