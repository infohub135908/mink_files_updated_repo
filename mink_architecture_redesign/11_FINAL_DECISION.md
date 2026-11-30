# Final decision

## Verdict: EXPERIMENTALLY UNSUPPORTED

MINK-CPR is not accepted. The Gated-Delta/attention hybrid is mathematically sound as a composition of established mechanisms and passes causal/numerical checks, but has not shown a retrieval or efficiency advantage. It fails associative retrieval in the executed tiny test and has only a one-seed copy result.

MINK should next build the 300M **GQA FlashAttention Transformer pilot**, not a full 300M training run and not a custom CPR/delta model. The pilot must first verify ROCm kernels, memory, throughput, and the protocol gates at 20M–50M. HGD deserves AMD validation only as a matched ablation using a maintained, kernel-backed implementation.

This decision may change only with multi-seed, matched-compute evidence showing hybrid non-inferior exact retrieval and a measured efficiency advantage.
