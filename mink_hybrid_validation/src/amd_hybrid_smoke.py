"""Fail-closed upstream FLA hybrid smoke test; run only after approved AMD allocation.

The architecture adapter is deliberately not created until installed FLA signatures
are recorded: API drift must be resolved from the pinned upstream checkout, not
guessed in a CPU-only workspace.
"""
from __future__ import annotations
import json, subprocess, torch
def fail(x): raise RuntimeError("HYBRID SMOKE FAILED: "+x)
def cmd(x):
 try:return subprocess.check_output(x,text=True,stderr=subprocess.STDOUT).strip()
 except Exception:return "unavailable"
def main():
 if not torch.cuda.is_available():fail("no HIP device")
 if not torch.version.hip:fail("not a ROCm PyTorch build")
 try:
  import fla
  from fla.layers import KimiDeltaAttention,GatedDeltaNet
 except Exception as e:raise RuntimeError("HYBRID SMOKE FAILED: required upstream FLA KDA/GDN classes unavailable") from e
 print(json.dumps({"status":"PREFLIGHT_PASS_ONLY","device":torch.cuda.get_device_name(0),"rocm":torch.version.hip,"torch":torch.__version__,"fla":getattr(fla,"__version__","unknown"),"kda_class":f"{KimiDeltaAttention.__module__}.{KimiDeltaAttention.__name__}","gdn_class":f"{GatedDeltaNet.__module__}.{GatedDeltaNet.__name__}","rocm_smi":cmd(["rocm-smi","--showproductname"]),"next_required":"Pin FLA git commit and signatures; implement adapter; compare full/chunkwise outputs+gradients to FLA reference; then measure model training."},indent=2))
if __name__=="__main__":main()
