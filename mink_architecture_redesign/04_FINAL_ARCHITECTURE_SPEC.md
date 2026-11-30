# Final architecture specification: MINK-GQA baseline

The final engineering recommendation is a modern causal GQA Transformer. This is the evidence-first choice; it is not claimed to be novel.

For token ids `x:[B,T]`, hidden width `d`, query heads `Hq`, KV heads `Hkv`, head width `dh=d/Hq`, and GQA group `g=Hq/Hkv`:

```text
h_0 = E[x]                                      [B,T,d]
u_l = RMSNorm(h_l)                              [B,T,d]
Q = u_l W_Q                                    [B,T,Hq,dh]
K,V = u_l W_K, u_l W_V                         [B,T,Hkv,dh]
A_t = softmax((Q_t K_<=t^T)/sqrt(dh) + RoPE) V_<=t
h'_l = h_l + W_O A                             [B,T,d]
h_(l+1) = h'_l + W_down(SiLU(h'_l W_gate) * h'_l W_up)
logits_t = E^T RMSNorm(h_L,t) + b              [B,V]
```

`K,V` are replicated logically from each KV head to its query group, not materialized. The causal mask permits only positions `s<=t`; RoPE is applied to Q/K. FlashAttention computes the same masked softmax output with tiled IO.

### Selected 300M configuration

`V=48,000`, tied embeddings, `d=1024`, `L=24`, `Hq=16`, `Hkv=4`, `dh=64`, SwiGLU hidden `2731`, RoPE, RMSNorm, no learned absolute table. The analytical count is 313.5M before small implementation-specific embeddings/norm/bias choices. Use a 4K pilot before 8K/16K curriculum; do not assert a useful context horizon without retrieval results.

### Causality and state

Training uses a strict triangular mask. Decode stores per-layer `K,V:[Hkv,context,dh]`, so cache growth is `2*L*Hkv*dh` BF16 values/token: for the 300M design, 12,288 BF16 values = 24,576 bytes/token (24 KiB); 8K cache ≈192 MiB and 32K ≈768 MiB, excluding allocator overhead. This is four times smaller than the corresponding 16-KV-head MHA cache, but not constant.

### HGD research variant

Replace selected layers by kernel-backed Gated Delta layers and local-window GQA while keeping global GQA every fourth layer. Its causal delta equation is specified in candidate B. It may lower decode state, but must first match exact retrieval; no scale configuration is approved from the CPU reference.
