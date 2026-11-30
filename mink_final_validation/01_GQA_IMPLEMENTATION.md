# GQA implementation

`src/gqa_model.py` implements the specified causal Transformer: configurable query/KV head counts, GQA, RoPE, RMSNorm, SwiGLU, residual blocks, tied embedding/output matrix, causal masking, and configurable vocabulary/width/depth/context.

For each layer with `d`, `Hq`, `Hkv`, and `dh=d/Hq`, Q is `[B,T,Hq,dh]`; K,V are `[B,T,Hkv,dh]`; `Hq/Hkv` query heads share every KV head. RoPE is applied to Q/K. The mathematical CPU backend expands KV heads only for the reference calculation. It is not FlashAttention.

The exact target configuration is `V=48,000, d=1,024, L=24, Hq=16, Hkv=4, dh=64, ffn=2,731`, with 313,467,904 parameters. The independent closed-form count and executable module count agree. This is 313.5M when rounded, as requested.

Executed local test: `tests/test_gqa.py` passes shapes, finite values, gradients, exhaustive future-suffix perturbation at all 33 positions, and target parameter validation. FlashAttention was not enabled locally: the installed PyTorch is CPU-only and `flash_attn` is absent.
