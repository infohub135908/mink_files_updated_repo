# Official FLA upstream audit

## Status: PARTIALLY VERIFIED

Official upstream inspected: `https://github.com/fla-org/flash-linear-attention` at `b967a5b1fd0f3b306f902e8b0ddf83f026293c7b` (resolved by `git ls-remote` on 2026-11-29). No package was installed locally.

## Source evidence

- `fla/layers/__init__.py` exports `KimiDeltaAttention` and `GatedDeltaNet`.
- `fla/layers/kda.py` defines `KimiDeltaAttention`, accepts `hidden_size`, `head_dim`, `num_heads`, `num_v_heads`, `mode`, short-convolution and cache controls; `forward` returns `(hidden_states, attentions, cache)`.
- `fla/layers/gated_deltanet.py` defines `GatedDeltaNet` with a comparable layer/cache interface.
- Both routes import kernel functions from `fla.ops.kda` / `fla.ops.gated_delta_rule`; an import is therefore not proof that a particular AMD kernel ran.
- `pyproject.toml` requires Python >=3.10, base `transformers` and `einops`; its ROCm extra requires `torch>=2.7.0` and relies on a matching PyTorch wheel index for the Triton flavour.

The upstream README documents `pip install --index-url https://download.pytorch.org/whl/rocm7.2 torch` followed by `pip install flash-linear-attention[rocm]`. Its platform-agnostic statement and CPU extra are upstream claims; neither KDA nor GDN CPU execution was verified in this environment.

## Local compatibility

| Check | Result |
|---|---|
| Python | 3.14.6; version requirement is compatible by comparison, but not an upstream-tested guarantee |
| PyTorch | 2.14.0+cpu; no ROCm/HIP |
| `fla` import | BLOCKED: not installed |
| Triton | BLOCKED: not installed |
| KDA/GDN official layer test | BLOCKED: no official package and no AMD GPU |
| MINK hybrid assembly | BLOCKED: no wrapper, parameter audit, or kernel test |

## AMD-specific evidence

AMD's current Primus KDA guide documents a 300M pure-KDA recipe validated on 8× MI300X, ROCm >=7.0, and `rocm/primus:v26.2`. It also documents a ROCm KDA autotune limitation that removes some `num_stages=4` candidates. This supports an AMD validation path; it does not validate MINK's custom hybrid.

## Conclusion

The official implementations and public class names are **VERIFIED** upstream. Faithful MINK integration is **BLOCKED** until the pinned official package is installed on the approved ROCm environment and a real wrapper plus parameter-matched architecture are implemented and tested.
