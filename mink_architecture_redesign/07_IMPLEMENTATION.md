# Implementation

`src/models.py` implements three readable CPU references: full causal attention (`transformer`), a sequential Gated Delta memory (`delta`), and the HGD hybrid (`hybrid`). `src/train_synthetic.py` supplies seeded training for local, delayed-copy, and associative tasks. These are educational references, not a fused MI300X implementation.

Dependencies used: Python 3.14.6, PyTorch 2.14.0+cpu, standard library. No packages were installed. The checked local environment has no CUDA/ROCm device, no Triton, no `mamba_ssm`, and no `fla` package.

For production, start with the Transformer in a supported ROCm PyTorch/Primus image and verified FlashAttention. Do not port the Python `for`-loop delta layer as a production kernel. Use a maintained Gated DeltaNet implementation only after checking its ROCm support, correctness, reproducibility, and licenses.
