# Architecture and source audit

## Verified control

`mink_final_validation/src/gqa_model.py` is the authority for the control. It implements causal grouped-query attention with RoPE, RMSNorm, SwiGLU, residual connections, tied embeddings/output, and a fail-closed FlashAttention option. `mink_313m_config()` specifies `V=48,000`, `d=1,024`, 24 layers, 16 query heads, 4 KV heads, head dimension 64, and FFN width 2,731. Its closed form and unit test give **313,467,904** parameters. The source pilot JSON specifies `d=512`, 6 layers, 8/2 Q/KV heads and FFN 1,366; the executable count is **41,103,872**.

The current control's local math backend is CPU correctness only; `flash_attn` is not installed locally. The existing AMD smoke test fails closed without an MI300X/HIP device and has not passed on AMD.

## Candidate definitions

- **Pure KDA:** official FLA Kimi Delta Attention, not a MINK-written approximation. AMD documents a KDA cell with short convolution, output/decay gates, no positional encoding, and a delta recurrence. The published AMD 300M recipe is not parameter-compatible with MINK by default (1024 hidden, 12 KDA + 12 MLP sublayers, 128K tokenizer, 0.302B parameters).
- **KDA + GQA:** planned 24-layer pattern `(KDA,KDA,KDA,GQA) × 6`. KDA uses its upstream positional/recurrent mechanism; only GQA layers use the MINK RoPE/GQA implementation. No custom hybrid model exists yet because upstream FLA is absent.
- **Pure GDN:** official FLA Gated DeltaNet only. AMD’s current guide reports FLA-parity validation for a different 300M/1B family, but this does not establish parity for MINK.
- **GDN + GQA:** planned `(GDN,GDN,GDN,GQA) × 6`; alternate `1:1` schedule is `(recurrent,GQA) × 12`.
- **Integral DeltaNet:** research-only. The 24 November 2026 paper proposes fast/slow delta-state integration and a chunkwise form, but the official repository requires CUDA PyTorch and has no established MI300X path in its README.

## Local source gaps

No actual tokenizer, corpus/data pipeline, checkpoint trainer, full optimizer configuration, packed-sequence code, or FLA checkout is present in `D:\code\mink`. Therefore language-model, coding, checkpoint, and full recurrent correctness claims cannot be executed locally. This is a blocking fact, not an implementation detail to hide.

## AMD feasibility evidence

AMD’s [KDA guide](https://rocm.docs.amd.com/projects/primus/en/v26.9/04-technical-guides/hybrid-models/kda-guide.html) documents an FLA-validated 300M pure-KDA workflow on 8×MI300X using ROCm ≥7.0, `rocm/primus:v26.2`, and editable FLA/Triton kernels. The guide also documents ROCm Triton autotuning and layout hazards. AMD’s [hybrid guide](https://rocm.docs.amd.com/projects/primus/en/v26.7/04-technical-guides/hybrid-models/README.html) describes recurrent+attention Hylo models and FLA parity paths. This proves an upstream path exists; it does not prove a custom MINK 3:1 hybrid works, is parameter-matched, or performs well on one MI300X.

FLA’s upstream [repository](https://github.com/fla-org/flash-linear-attention) declares ROCm installation support and includes KDA/Gated DeltaNet; its current APIs/commits must be recorded from the allocated AMD host. [Integral DeltaNet](https://arxiv.org/abs/2611.32063) is too recent and its upstream requirements are CUDA-oriented, so it is not promoted.
