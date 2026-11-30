# AMD compatibility

## Proposed isolated environment (not provisioned)

| Component | Pin / requirement |
|---|---|
| Container | `rocm/pytorch-training:v25.9` (do not mix host-installed Python packages into it) |
| GPU | AMD Instinct MI300X, gfx942, 192 GB HBM3 |
| ROCm | 7.0.0 |
| PyTorch | `2.9.0.dev20250821+rocm7.0.0.lw.git125803b7` |
| Python | 3.10 |
| FlashAttention | 2.8.3 in AMD's documented image manifest |
| Triton | `3.4.0+rocm7.0.0.git56765e8c` in the same manifest |
| CK | image/build-provided Composable Kernel backend |

This is the exact set documented in AMD's MI300X training-image manifest. Record the image digest, `pip freeze`, `hipcc --version`, and `rocminfo` output at pilot start; abort if they differ without a documented compatibility revalidation. AMD's compatibility matrix also lists MI300X combinations for several later components, but those do not independently certify this custom training stack.

AMD's [FlashAttention documentation](https://rocm.docs.amd.com/en/docs-7.2.2/how-to/rocm-for-ai/inference-optimization/model-acceleration-libraries.html) says FA2 supports MHA/GQA/MQA and requires ROCm PyTorch plus Triton. It documents CK and Triton implementations. The selected head dimension (64) is within CK’s commonly documented ≤256 core envelope. The more feature-rich Triton path is documented as supporting BF16, causal masking, MQA/GQA, RoPE and backward for MI300/CDNA; this must be verified by the smoke test rather than assumed.

No AMD environment was created, modified, or measured. The Windows local machine must not be altered for this plan.

Sources: [AMD compatibility matrix](https://rocm.docs.amd.com/projects/llmextension/en/latest/about/compatibility-matrix.html), [AMD training image guide](https://rocm.docs.amd.com/en/docs-7.2.1/how-to/rocm-for-ai/training/benchmark-docker/previous-versions/pytorch-training-v25.9.html), [AMD FlashAttention guide](https://rocm.docs.amd.com/en/docs-7.2.2/how-to/rocm-for-ai/inference-optimization/model-acceleration-libraries.html), [MI300X specifications](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html).
