# MINK AI Total Architecture Redesign — Problem Definition

## 1. Verified Baseline Context
- **Repository:** `D:\code\mink` (branch `main`, commit `08cdc8cf8cac2abfa5057f8a59a142bfd5572cbc`, untouched).
- **Isolated Research Workspace:** `D:\mink_research\mink_prism_total_redesign_20261207\`.
- **Control Architecture:** `mink_final_validation/src/gqa_model.py` (SHA-256 `09CD0E452B85CF2BCB725036C0E069BCB81E1C8277282488AA87C5774A2D7C00`).
  - Target scale: `313,467,904` parameters (`vocab_size=48000, d_model=1024, layers=24, query_heads=16, kv_heads=4, ffn_hidden=2731, max_context=8192`, tied embeddings).
  - Pilot scale: `41,103,872` parameters (`vocab_size=48000, d_model=512, layers=6, query_heads=8, kv_heads=2, ffn_hidden=1366, max_context=4096`).
- **Tokenizer & Corpus Status:**
  - Native tokenizer package resides in `D:\code\mink\tokenizer\src\mink_tokenizer` (`PAD=0, BOS=1, EOS=2, byte_range=[3, 258]`), with `48,000` configured as the target model vocabulary (`TOKENIZER_AUDIT.md` / `FINAL_MISSION_REPORT.md`: production 48k tokenizer awaits corpus approval gates A-01..A-10).
  - Acquired raw corpus metadata (`MINK_MASTER_DATASET_SELECTION.csv`, `CORPUS_RECONCILIATION.json`): 42 acquired datasets (~6.97M records, ~44.59 GB UTF-8 bytes) plus additional cataloged candidates; exact MINK token counts remain `NOT_MEASURED` pending frozen 48k tokenizer.
- **Target Training Budget Reference:** ~30B tokens from 100% random initialization (roughly 100 tokens/parameter for a ~300M model), subject to independent token-budget evaluation.
- **Target Deployment / Training Accelerator (Future):** AMD Instinct MI300X (192 GB HBM3, 5.3 TB/s peak bandwidth, 1.3 PFLOP/s peak BF16; ROCm PyTorch / FlashAttention-2 / Triton). No GPU is locally available; current experiments execute on Intel Core i7-10700 (8C/16T) with 8 GB DDR4 RAM.

## 2. Historical Failures Diagnosed
1. **MINK-CPR (`mink_cpr_audit`)**: Wavelet lifting split/predict/update hierarchy passed causality, but failed delayed exact copy at chance (1.39%–1.56% vs 99.95%–100% for Transformer) and failed associative retrieval. Fixed pairwise splitting caused phase artifacts, low-rank updates bottlenecked exact token transport, and top-down synthesis across `L` levels eroded speed gains.
2. **HGD Hybrid (`mink_architecture_redesign`, `mink_hybrid_validation`)**: Naive sequential Gated Delta + local/global attention passed copy when a global attention layer was included (96.5% at 1,000 steps, 1 seed), but failed randomized associative retrieval at 1,000 steps, relied on sequential Python loops, and had no verified ROCm kernel or parameter-matched win.
3. **GQA Control (`mink_final_validation`)**: Strong on delayed copy (99.2%–100% at 1,000 steps) and code copy (100% at 1,000 steps), **but weak on randomized `unique_associative` retrieval** (4.69% at 1,000 steps; 17.19%–21.88% at 5,000 steps). Furthermore, full `[B, T, V]` logits materialization caused a major activation memory bottleneck (addressed in `problem3_gqa_efficiency_20261205` via chunked cross-entropy).

## 3. Phase I — First-Principles Reassessment of MINK-PRISM Across 13 Responsibilities

The original PRISM concept ("Predictive Residual Indexed Sparse Memory") proposes: (1) predict upcoming representation from context, (2) compute a residual/surprise signal, (3) select valuable items into a bounded memory, (4) retrieve relevant items, and (5) integrate them. Below is a rigorous reassessment of all 13 architectural responsibilities:

| # | Responsibility | Original PRISM Assumption | First-Principles Critique | Design Requirement |
|---|---|---|---|---|
| 1 | **Local processing** | Secondary to memory/prediction | Code & terminal syntax rely heavily on 2–4 token local patterns (identifiers, operators, indentation). Without local mixing, Transformers burn Layer-1 attention heads just to shift `t-1` into `t` (2-hop induction overhead). | Lightweight causal depthwise conv (`k=4`) or local mixer inside every block at `<1%` FLOPs. |
| 2 | **Long-range communication** | Bounded sparse memory slots | Bounded discrete slots drop rare facts once saturated or rely on non-associative eviction. Exact long-range recall of arbitrary identifiers requires content-addressable lookup. | Preserve at least periodic exact content-addressable pathways or high-capacity associative maps. |
| 3 | **Information retention** | Keep high-surprise items | **Critical flaw:** Locally predictable tokens in code (function signatures, variable types, config headers) often have *low* immediate surprise yet *high* future utility. Filtering by raw surprise discards foundational context. | Never discard low-surprise tokens before storage; use learned relevance/forgetting gates or key-conditioned residuals. |
| 4 | **Memory storage** | Explicit discrete slot bank | Discrete slot insertion/eviction requires irregular scatter/gather, sequential dependency on eviction indices, and brittle capacity limits on MI300X Tensor Cores. | Prefer dense, chunkwise-parallelizable matrix associative states (`[B, H, d_k, d_v]`) or structured KV caches. |
| 5 | **Memory retrieval** | Indexed sparse lookup | Top-$k$ token/slot indexing creates non-differentiable routing walls, gradient starvation on unselected slots, and irregular HBM reads. | Differentiable dense-GEMM retrieval (chunked linear/delta state or tiled FlashAttention GQA). |
| 6 | **Context compression** | Store residual only | Storing *only* `x_t - x_hat_t` corrupts raw token identity unless reconstruction is exact (CPR failed delayed copy for this exact reason). | Keep residual skips and cross-layer value residuals intact; compress only *old/background* associations, not the primary token stream. |
| 7 | **Prediction** | Auxiliary predictor per block | Running a separate predictor network wastes FLOPs/parameters if it only drives a heuristic filter. **Key insight:** the Delta Rule residual `v_t - S_{t-1}^T k_t` *is* a key-conditioned memory prediction residual that costs almost nothing extra and avoids erasing unstored keys. | Share computation with associative updates or LM head; avoid redundant predictor networks. |
| 8 | **Residual computation** | Surprise `||x_t - p_t||` | Raw L2 surprise conflates noise (random hashes/logs) with signal. End-to-end key-conditioned residual `v_t - S_{t-1}^T k_t` directly measures *novelty relative to what is already retrievable under key `k_t`*. | Use key-conditioned memory residual or learned sigmoid write gates rather than raw hidden-state surprise. |
| 9 | **Dynamic compute allocation** | Sparse memory triggering | Token-level `topk` across sequence length `T` **violates strict causality** (token `t`'s inclusion depends on future scores `s > t`). Irregular dynamic routing also hurts GPU occupancy. | Any conditional compute must be strictly causal per-token (channel/expert routing or per-token causal gating) and static-shape Tensor Core friendly. |
| 10 | **Information integration** | Gated addition of retrieved vector | Unbounded additive integration causes activation growth and attention sinks; standard attention lacks an output gate to suppress null retrievals. | Use RMSNorm + QK-Norm + learned sigmoid output gating (`g_t * out_t`) and residual scaling. |
| 11 | **Recurrent state updates** | Sequential slot writes | Token-by-token Python/CUDA loops kill training throughput on 30B tokens (`O(T)` sequential latency). | Any recurrent memory MUST admit an exact **chunkwise-parallel matrix formulation** (`WY` / block-scan GEMMs) during training. |
| 12 | **Gradient propagation** | Through sparse index & slots | Hard sparse selection blocks gradients; long unrolled recurrences suffer vanishing/exploding norms without bounded decay. | Keep decay gates `alpha_t in (0, 1)`, L2-normalized keys `k_t`, residual skips, and cross-layer anchor paths. |
| 13 | **Sequence parallelization** | Weak (sequential slot state) | Training 30B tokens at `T=4096..8192` requires high Tensor Core occupancy across sequence chunks. | Chunked parallel training within chunks + inter-chunk state scan; FlashAttention-2 on global anchor layers. |

## 4. Optimization Criteria for 30B-Token Regime
For a ~300M model trained from scratch on up to 30B tokens (~100 tokens/param), capacity and learning-per-FLOP matter as much as raw tokens/sec:
1. **Minimize wasted attention FLOPs & KV bandwidth** without losing exact associative recall.
2. **Accelerate induction-head formation** (fixing GQA's weak `unique_associative` learning curve).
3. **Preserve token-level representations across depth** (avoiding representation collapse in 24+ layers via value/hidden residuals).
4. **Maintain strict causality, chunk-vs-full equivalence, and pure dense GEMM compatibility for MI300X BF16.**
