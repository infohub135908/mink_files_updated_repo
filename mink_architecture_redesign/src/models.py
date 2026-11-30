"""Tiny causal references for the MINK architecture redesign.

These are mathematical CPU references, not optimized Gated DeltaNet kernels.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Literal, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__(); self.weight = nn.Parameter(torch.ones(d)); self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int) -> None:
        super().__init__(); self.gate = nn.Linear(d, hidden, bias=False); self.up = nn.Linear(d, hidden, bias=False); self.down = nn.Linear(hidden, d, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class CausalAttention(nn.Module):
    """Reference MHA with a finite optional causal window."""
    def __init__(self, d: int, heads: int, window: int | None = None) -> None:
        super().__init__()
        assert d % heads == 0
        self.heads, self.head_dim, self.window = heads, d // heads, window
        self.qkv = nn.Linear(d, 3 * d, bias=False); self.out = nn.Linear(d, d, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        index = torch.arange(t, device=x.device)
        allowed = index.view(-1, 1) >= index.view(1, -1)
        if self.window is not None:
            allowed &= (index.view(-1, 1) - index.view(1, -1)) < self.window
        scores = scores.masked_fill(~allowed.view(1, 1, t, t), float("-inf"))
        y = scores.softmax(-1) @ v
        return self.out(y.transpose(1, 2).reshape(b, t, d))


class GatedDeltaMemory(nn.Module):
    """A clear but sequential delta-rule associative memory reference.

    S_t = a_t S_(t-1) + b_t k_t (v_t - S_(t-1)^T k_t)^T.
    The tensor state is per head and has fixed sequence-independent size.  The
    production candidate requires a verified chunkwise/parallel ROCm kernel.
    """
    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        assert d % heads == 0
        self.heads, self.head_dim = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.decay = nn.Linear(d, heads, bias=True)
        self.write = nn.Linear(d, heads, bias=True)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, x: Tensor, return_state: bool = False) -> Tensor | Tuple[Tensor, Tensor]:
        b, t, d = x.shape; h, dh = self.heads, self.head_dim
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = F.normalize(q.view(b, t, h, dh), dim=-1)
        k = F.normalize(k.view(b, t, h, dh), dim=-1)
        v = v.view(b, t, h, dh)
        # State stores key-by-value mapping, [B,H,Dk,Dv].
        state = x.new_zeros(b, h, dh, dh)
        outputs = []
        decay = torch.sigmoid(self.decay(x)).transpose(1, 2)  # [B,H,T]
        write = torch.sigmoid(self.write(x)).transpose(1, 2)
        for i in range(t):
            ki, vi, qi = k[:, i], v[:, i], q[:, i]
            old = torch.einsum("bhd,bhde->bhe", ki, state)
            delta = vi - old
            state = decay[:, :, i, None, None] * state + write[:, :, i, None, None] * torch.einsum("bhd,bhe->bhde", ki, delta)
            outputs.append(torch.einsum("bhd,bhde->bhe", qi, state))
        y = torch.stack(outputs, dim=1).reshape(b, t, d)
        y = self.out(y)
        return (y, state) if return_state else y


MixerKind = Literal["global", "local", "delta"]


class Block(nn.Module):
    def __init__(self, d: int, heads: int, hidden: int, kind: MixerKind, local_window: int) -> None:
        super().__init__()
        self.kind = kind; self.norm1 = RMSNorm(d); self.norm2 = RMSNorm(d); self.ffn = SwiGLU(d, hidden)
        if kind == "delta": self.mixer: nn.Module = GatedDeltaMemory(d, heads)
        else: self.mixer = CausalAttention(d, heads, None if kind == "global" else local_window)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.mixer(self.norm1(x))
        return x + self.ffn(self.norm2(x))


@dataclass
class ModelConfig:
    vocab_size: int = 64
    d_model: int = 64
    heads: int = 4
    hidden: int = 192
    max_length: int = 256
    layers: Tuple[MixerKind, ...] = ("delta", "local", "global", "delta")
    local_window: int = 16


class TinyLM(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__(); self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position = nn.Embedding(config.max_length, config.d_model)
        self.blocks = nn.ModuleList([Block(config.d_model, config.heads, config.hidden, kind, config.local_window) for kind in config.layers])
        self.norm = RMSNorm(config.d_model); self.bias = nn.Parameter(torch.zeros(config.vocab_size))

    def forward(self, tokens: Tensor) -> Tensor:
        b, t = tokens.shape
        if t > self.config.max_length: raise ValueError("sequence exceeds configured position table")
        pos = torch.arange(t, device=tokens.device).view(1, t)
        h = self.embedding(tokens) + self.position(pos)
        for block in self.blocks: h = block(h)
        return F.linear(self.norm(h), self.embedding.weight, self.bias)

    @torch.no_grad()
    def recurrent_state_elements(self) -> int:
        return sum(block.mixer.heads * block.mixer.head_dim ** 2 for block in self.blocks if block.kind == "delta")


def make_model(kind: Literal["transformer", "delta", "hybrid"], vocab_size: int = 64, d_model: int = 64) -> TinyLM:
    common = dict(vocab_size=vocab_size, d_model=d_model, heads=4, hidden=3 * d_model, max_length=256, local_window=16)
    if kind == "transformer": return TinyLM(ModelConfig(**common, layers=("global",) * 4))
    if kind == "delta": return TinyLM(ModelConfig(**common, layers=("delta",) * 4))
    return TinyLM(ModelConfig(**common, layers=("delta", "local", "global", "delta")))


def parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def lm_loss(logits: Tensor, tokens: Tensor) -> Tensor:
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1))
