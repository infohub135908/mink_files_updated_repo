"""Faithful causal GQA + RoPE Transformer reference.

`backend='flash_attn'` is fail-closed: it raises unless flash_attn is imported.
The local `math` backend is for CPU correctness only and is never labelled Flash.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal
import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F

AttentionBackend = Literal["math", "sdpa", "flash_attn"]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__(); self.weight=nn.Parameter(torch.ones(dim)); self.eps=eps
    def forward(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight


def apply_rope(x: Tensor, positions: Tensor, theta: float = 10000.0) -> Tensor:
    """RoPE for x:[B,T,H,D] with even D; positions:[T]."""
    d=x.shape[-1]
    if d % 2: raise ValueError("RoPE requires an even head dimension")
    inv=1.0/(theta ** (torch.arange(0,d,2,device=x.device,dtype=torch.float32)/d))
    angles=positions.float().unsqueeze(-1)*inv
    cos,sin=angles.cos().to(x.dtype)[None,:,None,:],angles.sin().to(x.dtype)[None,:,None,:]
    even,odd=x[...,0::2],x[...,1::2]
    return torch.stack((even*cos-odd*sin, even*sin+odd*cos),dim=-1).flatten(-2)


class GQAAttention(nn.Module):
    def __init__(self, dim: int, query_heads: int, kv_heads: int, backend: AttentionBackend="math"):
        super().__init__()
        if dim % query_heads or query_heads % kv_heads: raise ValueError("invalid GQA dimensions")
        self.dim,self.query_heads,self.kv_heads,self.head_dim,self.backend=dim,query_heads,kv_heads,dim//query_heads,backend
        kv_dim=kv_heads*self.head_dim
        self.q=nn.Linear(dim,dim,bias=False); self.k=nn.Linear(dim,kv_dim,bias=False); self.v=nn.Linear(dim,kv_dim,bias=False); self.o=nn.Linear(dim,dim,bias=False)

    def _math(self,q:Tensor,k:Tensor,v:Tensor)->Tensor:
        # q [B,T,Hq,D]; k/v [B,T,Hkv,D]. Expand is a view, never a cache design.
        repeat=self.query_heads//self.kv_heads
        k=k.repeat_interleave(repeat,dim=2);v=v.repeat_interleave(repeat,dim=2)
        scores=torch.einsum("bthd,bshd->bhts",q,k)/math.sqrt(self.head_dim)
        t=q.shape[1]; mask=torch.ones(t,t,device=q.device,dtype=torch.bool).tril()
        scores=scores.masked_fill(~mask[None,None],float("-inf"))
        return torch.einsum("bhts,bshd->bthd",scores.softmax(-1),v)

    def forward(self,x:Tensor)->Tensor:
        b,t,_=x.shape; pos=torch.arange(t,device=x.device)
        q=apply_rope(self.q(x).view(b,t,self.query_heads,self.head_dim),pos)
        k=apply_rope(self.k(x).view(b,t,self.kv_heads,self.head_dim),pos);v=self.v(x).view(b,t,self.kv_heads,self.head_dim)
        if self.backend=="math": y=self._math(q,k,v)
        elif self.backend=="sdpa":
            # PyTorch's enable_gqa path is a permitted correctness backend, not Flash verification.
            y=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),is_causal=True,enable_gqa=True).transpose(1,2)
        else:
            try:
                from flash_attn import flash_attn_func
            except ImportError as e:
                raise RuntimeError("FlashAttention requested but flash_attn is unavailable; refusing fallback") from e
            try: y=flash_attn_func(q,k,v,causal=True)
            except Exception as e: raise RuntimeError("FlashAttention GQA causal call failed; refusing fallback") from e
        return self.o(y.reshape(b,t,self.dim))


class SwiGLU(nn.Module):
    def __init__(self,d:int,hidden:int):
        super().__init__();self.gate=nn.Linear(d,hidden,bias=False);self.up=nn.Linear(d,hidden,bias=False);self.down=nn.Linear(hidden,d,bias=False)
    def forward(self,x:Tensor)->Tensor:return self.down(F.silu(self.gate(x))*self.up(x))


class Block(nn.Module):
    def __init__(self,c:"GQAConfig"):
        super().__init__();self.n1=RMSNorm(c.d_model);self.attn=GQAAttention(c.d_model,c.query_heads,c.kv_heads,c.backend);self.n2=RMSNorm(c.d_model);self.ffn=SwiGLU(c.d_model,c.ffn_hidden)
    def forward(self,x:Tensor)->Tensor:
        x=x+self.attn(self.n1(x));return x+self.ffn(self.n2(x))


@dataclass
class GQAConfig:
    vocab_size:int=64; d_model:int=32; layers:int=3; query_heads:int=4; kv_heads:int=1; ffn_hidden:int=64; max_context:int=256; backend:AttentionBackend="math"


def mink_313m_config(backend:AttentionBackend="flash_attn")->GQAConfig:
    return GQAConfig(vocab_size=48000,d_model=1024,layers=24,query_heads=16,kv_heads=4,ffn_hidden=2731,max_context=8192,backend=backend)


def mink_41m_pilot_config(backend: AttentionBackend = "flash_attn") -> GQAConfig:
    """The parameter-matched CPU/GPU pilot control; not a training result."""
    return GQAConfig(vocab_size=48000,d_model=512,layers=6,query_heads=8,kv_heads=2,ffn_hidden=1366,max_context=4096,backend=backend)


class GQATransformer(nn.Module):
    def __init__(self,c:GQAConfig):
        super().__init__();self.config=c;self.embedding=nn.Embedding(c.vocab_size,c.d_model);self.blocks=nn.ModuleList([Block(c) for _ in range(c.layers)]);self.norm=RMSNorm(c.d_model)
    def forward(self,tokens:Tensor)->Tensor:
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape [batch, sequence]")
        if tokens.dtype != torch.long:
            raise TypeError("tokens must use torch.long token IDs")
        if tokens.shape[1]>self.config.max_context:raise ValueError("context exceeds configured maximum")
        if tokens.numel() and (tokens.min().item() < 0 or tokens.max().item() >= self.config.vocab_size):
            raise ValueError("token IDs are outside the configured vocabulary range")
        x=self.embedding(tokens)
        for block in self.blocks:x=block(x)
        return F.linear(self.norm(x),self.embedding.weight)


def parameter_count(model:nn.Module)->int:return sum(p.numel() for p in model.parameters() if p.requires_grad)
def expected_parameter_count(c:GQAConfig)->int:
    d,hkv,hd=c.d_model,c.kv_heads,c.d_model//c.query_heads;kv=hkv*hd
    per_layer=d*d+2*d*kv+d*d+3*d*c.ffn_hidden+2*d
    return c.vocab_size*d+c.layers*per_layer+d
def next_token_loss(logits:Tensor,tokens:Tensor)->Tensor:return F.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]),tokens[:,1:].reshape(-1))
