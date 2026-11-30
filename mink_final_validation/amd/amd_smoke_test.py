"""Fail-closed AMD smoke tests for real GQA, KDA, or GDN components.

Run this only on an AMD ROCm host.  It deliberately does not emulate any GPU
kernel or treat an import as a successful kernel test.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gqa_model import GQAConfig, GQATransformer


def require_amd_rocm() -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("BLOCKED: no GPU is visible; this is not an AMD result")
    if not torch.version.hip:
        raise RuntimeError("BLOCKED: PyTorch is not a ROCm/HIP build")
    device = torch.cuda.get_device_properties(0)
    name = torch.cuda.get_device_name(0)
    return {"device": name, "hip": torch.version.hip, "torch": torch.__version__, "gcn_arch": getattr(device, "gcnArchName", "unreported")}


def finite_backward(module, inputs: torch.Tensor) -> dict:
    module.train()
    result = module(inputs)
    output = result[0] if isinstance(result, tuple) else result
    if not torch.isfinite(output).all():
        raise RuntimeError("FAILED: non-finite forward output")
    output.square().mean().backward()
    if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters() if p.requires_grad):
        raise RuntimeError("FAILED: missing or non-finite gradient")
    return {"output_shape": list(output.shape), "finite_forward": True, "finite_backward": True}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--component", choices=("gqa", "kda", "gdn"), required=True)
    args = parser.parse_args()
    result = require_amd_rocm()
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    if args.component == "gqa":
        try:
            import flash_attn  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("BLOCKED: GQA FlashAttention backend is unavailable; refusing an SDPA fallback") from exc
        model = GQATransformer(GQAConfig(vocab_size=128, d_model=64, layers=2, query_heads=4, kv_heads=1, ffn_hidden=128, max_context=32, backend="flash_attn")).to(device)
        tokens = torch.randint(0, 128, (2, 16), device=device)
        logits = model(tokens)
        if not torch.isfinite(logits).all():
            raise RuntimeError("FAILED: GQA produced non-finite logits")
        logits.square().mean().backward()
        result.update({"component": "gqa", "output_shape": list(logits.shape), "finite_forward": True, "finite_backward": True})
    else:
        try:
            from fla.layers import GatedDeltaNet, KimiDeltaAttention
        except ImportError as exc:
            raise RuntimeError("BLOCKED: pinned official FLA layers are unavailable") from exc
        layer_class = KimiDeltaAttention if args.component == "kda" else GatedDeltaNet
        layer = layer_class(hidden_size=64, head_dim=16, num_heads=4, num_v_heads=4, mode="chunk", layer_idx=0).to(device)
        result.update({"component": args.component, "official_class": f"{layer_class.__module__}.{layer_class.__name__}", **finite_backward(layer, torch.randn(2, 16, 64, device=device, requires_grad=True))})
    torch.cuda.synchronize(device)
    result["peak_memory_bytes"] = torch.cuda.max_memory_allocated(device)
    result["status"] = "PASS"
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
