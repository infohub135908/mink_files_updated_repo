# Stage 0 architecture and source audit

## Scope and outcome

This audit was performed before any benchmark adapter or training code was written.

### PRAXIS v2

`D:\code\mink` does **not** contain a class, module, or source reference named `PRAXISV2`, `PRAXIS v2`, `KRAM`, `Anchor-KV`, or `Anchor-SharedKV`. The closest local implementation is `mink_architecture_redesign/src/models.py`, which describes itself as a *tiny causal reference* and exposes `GatedDeltaMemory`, `CausalAttention`, and `TinyLM`; it is not labeled or structurally documented as PRAXIS v2. It is therefore not an admissible substitution.

The exact frozen PRAXIS-v2 implementation available on this computer is external to the repository: `D:\mink_research\mink_prism_total_redesign_20261207\phase_ix\src\praxis_v2.py`. It defines `PRAXISV2Model` and `PRAXISV2Config` and imports the frozen Anchor/KRAM primitives from the adjacent research tree. It uses a scheduled stack of `anchor_kv`, `anchor_shared`, and `kram` blocks, tied input/output embeddings, RMS normalization, RoPE in the Anchor blocks, and KRAM's recurrent matrix state. This source has **not** been modified. Treating it as the PRAXIS contestant is a documented scope deviation from the request's “in this repository” wording, pending restoration of the source into the repository.

### Mamba-2

Official source: `upstream/mamba` at commit `e9594ce1c732d97440f0332fdc43170a2294dbfa` (Apache-2.0). `mamba_ssm/modules/mamba2_simple.py` defines `Mamba2Simple`: input projection to `[z, x, B, C, dt]`, depthwise causal convolution over `[x, B, C]`, softplus time steps, a negative exponential `A`, SSD scan, gated RMS normalization, and output projection. Its SSD reference formulation is in `mamba_ssm/modules/ssd_minimal.py`.

The official module cannot import on this CPU-only Windows environment because its package initialization imports Triton. Any executable Mamba result must therefore be a clearly separated mathematical CPU reference traced to this source; it cannot represent optimized Mamba performance.

### RetNet

Official source: Microsoft TorchScale, `upstream/torchscale` at commit `4d1e0e82e5adf86dd424f1463192635b73fc8efc` (MIT). The real retention core is `torchscale/component/multiscale_retention.py`; `torchscale/architecture/retnet.py` constructs the full decoder and supplies relative-position rotation/decay. The component implements the specified parallel, recurrent, and chunkwise-recurrent representations.

The retention core imports on CPU. The full TorchScale decoder additionally requires `fairscale`, which is absent; this does not justify silently replacing RetNet. CPU tests may directly exercise the official retention component with the official relative-position construction, while full-decoder tests remain dependency-gated.

## Environment

- Windows 11, Intel Core i7-10700 (8 cores / 16 logical processors).
- 8,322,273,280 bytes installed RAM.
- Python 3.14.6; PyTorch 2.14.0+cpu; CUDA/HIP unavailable.
- Local execution is forced to CPU. No cloud or accelerator resource was used.

## Gate decision

The three-way complete-model benchmark cannot yet enter a valid fairness comparison because PRAXIS v2 is absent from the named repository and Mamba-2 needs a CPU reference adapter. The source discrepancy and CPU-runtime limitation are recorded as blockers, not treated as failed model results.
