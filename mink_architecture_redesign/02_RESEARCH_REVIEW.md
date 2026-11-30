# Research review (investigated 29 November 2026)

## Primary evidence

- [FlashAttention](https://proceedings.neurips.cc/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract.html) is exact attention optimized for IO rather than an attention approximation. It reduces memory traffic but does not remove quadratic attention FLOPs.
- [GQA](https://arxiv.org/abs/2305.13245) uses fewer KV heads than query heads; it reduces decode-cache size/bandwidth while retaining content-addressable attention.
- [Mamba-2 / state-space duality](https://proceedings.mlr.press/v235/dao24a.html) derives a structured state-space formulation and reports a 2–8x faster core in its setting. This is relevant, not a guarantee on ROCm or MINK data.
- [Gated DeltaNet](https://proceedings.iclr.cc/paper_files/paper/2025/hash/4904fad153f6434a7bcf04465d4be2cc-Abstract-Conference.html) combines gated forgetting with a delta write and reports stronger retrieval/long-context results than listed linear baselines; its paper also evaluates hybrids with sliding-window attention.
- [Mamba-3](https://arxiv.org/abs/2603.15569) reports improved retrieval/state tracking and provides current prior art for recurrent candidates. It is not locally installed or benchmarked here.
- [Jelassi et al.](https://arxiv.org/abs/2402.01032) establishes a fixed-state copying limitation and empirically finds Transformer advantages on copy/retrieval. It motivates retaining some exact attention.
- [RetNet](https://arxiv.org/abs/2307.08621) is another parallel/recurrent/chunkwise-retention candidate, but has less direct current evidence here than Gated DeltaNet.

## AMD/ROCm evidence

AMD documents [MI300X](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html) as 192 GB HBM3, 5.3 TB/s peak bandwidth, and 1.3 PFLOP/s peak BF16. AMD's [ROCm model-acceleration documentation](https://rocm.docs.amd.com/en/docs-7.2.2/how-to/rocm-for-ai/inference-optimization/model-acceleration-libraries.html) documents FlashAttention-2 CK and Triton paths; the [training container documentation](https://rocm.docs.amd.com/en/docs-7.2.1/how-to/rocm-for-ai/training/benchmark-docker/previous-versions/pytorch-training-v25.9.html) lists MI300X-oriented PyTorch/FlashAttention/Triton stacks. These establish an implementation path, not MINK performance.

## Comparison

| Candidate family | Train / decode | Retrieval | Maturity / principal risk |
|---|---|---|---|
| FlashAttention GQA Transformer | `O(T^2d)` attention train; linear KV cache | exact softmax access | strongest kernel path; long prefill FLOPs/cache |
| Gated Delta / Mamba-like | nominal linear sequence work; fixed state decode | compressed associative state | kernel and exact-copy risk |
| Hybrid delta + local + global attention | mixed | exact in global layers; compressed otherwise | schedule/kernel co-design and no demonstrated MINK win |

The research conclusion is not “attention everywhere.” It is that **a fixed state must not be the only route to distant exact information**.
