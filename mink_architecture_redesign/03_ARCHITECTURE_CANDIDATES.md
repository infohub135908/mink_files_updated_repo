# Architecture candidates

## A — Efficient Transformer baseline (selected production baseline)

```text
tokens -> embedding + RoPE -> [RMSNorm -> GQA causal attention -> residual -> RMSNorm -> SwiGLU -> residual]^L -> tied LM head
```

GQA preserves full causal content addressing; FlashAttention is used at implementation time. Pros: strongest exact retrieval and mature ROCm path. Cons: quadratic prefill and linear growing KV cache.

## B — Gated Delta memory model (research baseline)

```text
tokens -> [RMSNorm -> gated delta associative memory -> residual -> SwiGLU -> residual]^L -> head
```

For head `h`, `S_t^h = alpha_t^h S_(t-1)^h + beta_t^h k_t^h(v_t^h - (S_(t-1)^h)^T k_t^h)^T`; read is `(S_t^h)^T q_t^h`. `S` is fixed-size `d_h x d_h`. Pros: constant-state decode, controlled overwrite. Cons: compressed state is not arbitrary exact retrieval; fast training requires a proven chunkwise/parallel kernel.

## C — HGD hybrid: delta + local + global attention (research candidate)

```text
embedding -> Delta -> Local window attention -> Global GQA attention -> Delta -> head
                     cheap nearby syntax       exact global retrieval
```

This is a composition of established components, not original architecture. The global layer gives content-based retrieval; delta layers can carry cheap state; local attention handles nearby code syntax. A scale version should repeat a 3:1 or 2:1 delta/local-to-global schedule and must ablate schedule density.

## Selection

Candidate A is selected for the first controlled AMD model because it has the best implementation evidence. Candidate C is selected only for a matched pilot. Candidate B is retained as a diagnostic baseline, not a product path.
