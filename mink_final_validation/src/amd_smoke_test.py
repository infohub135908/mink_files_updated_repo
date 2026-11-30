"""Fail-closed MI300X FlashAttention GQA smoke test. Run only on AMD Linux."""
from __future__ import annotations
import argparse,json,subprocess,time
import torch
import torch.nn.functional as F

def die(message:str)->None: raise RuntimeError("SMOKE TEST FAILED: "+message)
def command(args):
 try:return subprocess.check_output(args,text=True,stderr=subprocess.STDOUT).strip()
 except Exception:return "unavailable"
def rope(x):
 # x [B,T,H,D]; the model's D=64 is even.
 d=x.shape[-1]; inv=1/(10000 ** (torch.arange(0,d,2,device=x.device,dtype=torch.float32)/d)); angle=torch.arange(x.shape[1],device=x.device)[:,None]*inv;co,si=angle.cos().to(x.dtype)[None,:,None],angle.sin().to(x.dtype)[None,:,None]
 a,b=x[...,0::2],x[...,1::2];return torch.stack((a*co-b*si,a*si+b*co),-1).flatten(-2)
def reference_attention(q,k,v):
 # exact small causal GQA reference for the correctness probe.
 k=k.repeat_interleave(q.shape[2]//k.shape[2],2);v=v.repeat_interleave(q.shape[2]//v.shape[2],2);s=torch.einsum("bthd,bshd->bhts",q,k)/(q.shape[-1]**.5);t=q.shape[1];s=s.masked_fill(~torch.ones(t,t,device=q.device,dtype=torch.bool).tril()[None,None],float("-inf"));return torch.einsum("bhts,bshd->bthd",s.softmax(-1),v)
def main():
 p=argparse.ArgumentParser();p.add_argument("--length",type=int,default=2048);p.add_argument("--batch",type=int,default=1);p.add_argument("--heads",type=int,default=16);p.add_argument("--kv-heads",type=int,default=4);p.add_argument("--head-dim",type=int,default=64);p.add_argument("--warmup",type=int,default=5);p.add_argument("--steps",type=int,default=20);a=p.parse_args()
 if not torch.cuda.is_available():die("no HIP/CUDA device visible")
 name=torch.cuda.get_device_name(0);props=torch.cuda.get_device_properties(0);hip=getattr(torch.version,"hip",None)
 if not hip:die("PyTorch is not a ROCm/HIP build")
 if "MI300" not in name.upper() and "GFX942" not in name.upper():die(f"expected MI300X/gfx942, got {name}")
 try:
  import flash_attn
  from flash_attn import flash_attn_func
 except ImportError as e:die("flash_attn unavailable; refusing SDPA/eager fallback")
 if a.heads%a.kv_heads:die("query heads must divide KV heads")
 device="cuda";dtype=torch.bfloat16
 # [B,T,H,D] is the FlashAttention public-layout convention; GQA uses Hq != Hkv.
 q=torch.randn(a.batch,a.length,a.heads,a.head_dim,device=device,dtype=dtype,requires_grad=True)
 k=torch.randn(a.batch,a.length,a.kv_heads,a.head_dim,device=device,dtype=dtype,requires_grad=True)
 v=torch.randn_like(k,requires_grad=True)
 q_rope,k_rope=rope(q),rope(k)
 try: y=flash_attn_func(q_rope,k_rope,v,causal=True)
 except Exception as e:die(f"FlashAttention GQA causal forward failed: {type(e).__name__}: {e}")
 if not torch.isfinite(y).all():die("NaN/Inf in FlashAttention forward")
 try:
  (y.float().square().mean()).backward()
 except Exception as e:die(f"FlashAttention backward failed: {type(e).__name__}: {e}")
 if any(z.grad is None or not torch.isfinite(z.grad).all() for z in (q,k,v)):die("missing or nonfinite Q/K/V gradients")
 # Future perturbation: first half output must be byte-for-byte/effectively unchanged.
 with torch.no_grad():
  # Verify GQA + RoPE against a small exact reference, then causality with RoPE.
  n=min(32,a.length);fa_small=flash_attn_func(q_rope[:,:n],k_rope[:,:n],v[:,:n],causal=True);ref_small=reference_attention(q_rope[:,:n].float(),k_rope[:,:n].float(),v[:,:n].float()).to(dtype);err=(fa_small-ref_small).abs().max().item()
  if err>.05:die(f"GQA/RoPE output differs from reference, max error {err}")
  base=flash_attn_func(q_rope.detach(),k_rope.detach(),v.detach(),causal=True);k2=k.detach().clone();v2=v.detach().clone();k2[:,a.length//2:]+=1;v2[:,a.length//2:]-=1;changed=flash_attn_func(q_rope.detach(),rope(k2),v2,causal=True)
  diff=(base[:,:a.length//2]-changed[:,:a.length//2]).abs().max().item()
  if diff!=0.0:die(f"causal violation, prefix maximum difference {diff}")
 torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
 for _ in range(a.warmup):flash_attn_func(q_rope,k_rope,v,causal=True)
 torch.cuda.synchronize();start=time.perf_counter()
 for _ in range(a.steps):flash_attn_func(q_rope,k_rope,v,causal=True)
 torch.cuda.synchronize();seconds=time.perf_counter()-start
 report={"status":"PASS","device":name,"device_capability":str(getattr(props,"gcnArchName","unknown")),"rocm_version":hip,"torch_version":torch.__version__,"flash_attn_version":getattr(flash_attn,"__version__","unknown"),"backend":"flash_attn_func (required; no fallback)","dtype":"bfloat16","gqa":{"query_heads":a.heads,"kv_heads":a.kv_heads,"head_dim":a.head_dim,"rope_reference_max_error":err},"forward":"PASS","backward":"PASS","causality":"PASS","peak_allocated_bytes":torch.cuda.max_memory_allocated(),"tokens_per_second":round(a.batch*a.length*a.steps/seconds,2),"smi":command(["rocm-smi","--showproductname","--showuniqueid"])}
 print(json.dumps(report,indent=2))
if __name__=="__main__":main()
