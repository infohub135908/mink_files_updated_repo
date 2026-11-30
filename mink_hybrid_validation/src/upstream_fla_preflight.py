"""Fail-closed preflight for official FLA KDA/Gated DeltaNet experiments.

It intentionally does not implement KDA/GDN. A missing upstream package is a
blocked experiment, not permission to substitute a Python recurrence.
"""
from __future__ import annotations
import importlib, json, platform, sys
import torch

def fail(reason: str) -> None: raise RuntimeError("FLA PREFLIGHT FAILED: " + reason)
def main() -> None:
    if not torch.cuda.is_available(): fail("no HIP/CUDA device; do not benchmark recurrent kernels on CPU")
    if not getattr(torch.version, "hip", None): fail("PyTorch is not a ROCm build")
    try: fla=importlib.import_module("fla")
    except ImportError as exc: raise RuntimeError("FLA PREFLIGHT FAILED: official flash-linear-attention package is not installed") from exc
    try:
        layers=importlib.import_module("fla.layers")
        kda=getattr(layers,"KimiDeltaAttention")
        gdn=getattr(layers,"GatedDeltaNet")
    except (ImportError,AttributeError) as exc: raise RuntimeError("FLA PREFLIGHT FAILED: installed FLA does not expose expected upstream KDA/GatedDeltaNet layers") from exc
    print(json.dumps({"status":"PASS","python":sys.version,"platform":platform.platform(),"rocm":torch.version.hip,"torch":torch.__version__,"fla_version":getattr(fla,"__version__","unknown"),"kda_class":f"{kda.__module__}.{kda.__name__}","gdn_class":f"{gdn.__module__}.{gdn.__name__}","device":torch.cuda.get_device_name(0),"warning":"This preflight is not parity or throughput evidence. Run official FLA/Primus parity before training."},indent=2))
if __name__=="__main__": main()
