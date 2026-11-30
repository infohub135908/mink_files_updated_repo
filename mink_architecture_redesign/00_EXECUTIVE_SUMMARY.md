# MINK architecture redesign: executive summary

## Recommendation

Build a **modern decoder-only Transformer** as MINK's first serious 300M-scale model: causal FlashAttention-2, grouped-query attention (GQA), RoPE, RMSNorm, SwiGLU, tied embeddings, BF16, activation checkpointing, and a tokenizer that preserves code syntax. Treat a **Gated-Delta/attention hybrid** as a small, separately gated research experiment—not the production starting point.

This is deliberately not a novelty claim. The evidence supports exact content-addressable attention for technical identifiers and copying, while current delta/SSM mechanisms are a promising efficiency complement whose benefit must be demonstrated on MINK's own retrieval suite.

## Why

- CPR v0.2 was causal but failed its exact-copy gate at chance; a matched Transformer reached ~100% on that task.
- The redesign prototype reproduced the key split: a hybrid with an exact global-attention layer reached 96.5% delayed copy after 1,000 steps, whereas the delta-only reference was chance after 300. This is one seed, tiny scale, and not a quality/throughput win.
- Randomized associative retrieval did not learn for either tiny model after 1,000 steps. This blocks GPU-scale acceptance.
- AMD supports ROCm PyTorch, FlashAttention 2 (CK/Triton backends), and MI300X has 192 GB HBM3 / 5.3 TB/s, making a standard Transformer materially lower implementation risk than a custom recurrent kernel.

## Final recommendation

**Do not scale CPR. Do not start a 300M full run yet.** First run an AMD pilot with the optimized Transformer and a kernel-backed Gated DeltaNet hybrid under identical tokens/FLOPs, using the protocol in `08_EXPERIMENT_PROTOCOL.md`. Only promote the hybrid if it matches exact retrieval and improves a measured memory, throughput, or quality-per-compute frontier.
