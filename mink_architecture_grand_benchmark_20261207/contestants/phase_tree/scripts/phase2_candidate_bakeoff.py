"""Phase II Controlled Candidate Bake-Off on CPU.

Compares 5 genuinely distinct architectural candidates against the untouched
GQA+RoPE Transformer control at matched ~35K parameter budget:
  0. gqa_control  : Faithful GQA + RoPE Transformer (4 layers)
  1. prism_classic: Predictive Residual + M-slot soft-indexed sparse memory
  2. ms_psn       : Multi-Scale Predictive State Network (pure recurrent, chunked WY)
  3. ccsa         : Chunk-Compressed Sparse Anchor Attention (pure attention)
  4. prism_x      : Conv-primed Chunkwise KRAM + QK-Norm GQA Anchor + ValueRes
  5. cl_adagqa    : Cross-Layer KV-Shared + Conv-primed + Token-Adaptive GQA

Every candidate is verified for strict causality before benchmarking.
"""
from __future__ import annotations

import csv
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "baseline"))

from gqa_model import GQAConfig, GQATransformer, RMSNorm, SwiGLU, apply_rope, next_token_loss, parameter_count
from retrieval_tasks import SEP, answer_accuracy, answer_loss, unique_associative


class CausalShortConv(nn.Module):
    """Causal depthwise 1D convolution of kernel size k with SiLU residual."""
    def __init__(self, dim: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.k = kernel_size
        self.conv = nn.Conv1d(dim, dim, kernel_size, groups=dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.transpose(1, 2)
        y = F.pad(y, (self.k - 1, 0))
        y = self.conv(y).transpose(1, 2)
        return x + F.silu(y)


def chunk_kram(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunkwise-parallel exact WY Key-Residual Associative Memory (decay-before-delta).

    q, k, v: [B, T, H, D]
    alpha, beta: [B, T, H]
    """
    b, t, h, dh = q.shape
    c = chunk_size
    pad = (c - t % c) % c
    if pad:
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        alpha = F.pad(alpha, (0, 0, 0, pad), value=1.0)
        beta = F.pad(beta, (0, 0, 0, pad), value=0.0)
    t_pad = q.shape[1]
    n_chunks = t_pad // c

    q_c = q.permute(0, 2, 1, 3).reshape(b, h, n_chunks, c, dh)
    k_c = k.permute(0, 2, 1, 3).reshape(b, h, n_chunks, c, dh)
    v_c = v.permute(0, 2, 1, 3).reshape(b, h, n_chunks, c, dh)
    alpha_c = alpha.permute(0, 2, 1).reshape(b, h, n_chunks, c).clamp(min=1e-6)
    beta_c = beta.permute(0, 2, 1).reshape(b, h, n_chunks, c)

    log_a = torch.log(alpha_c)
    g = torch.cumsum(log_a, dim=-1)
    g_exp = torch.exp(g)
    diff = g.unsqueeze(-1) - g.unsqueeze(-2)
    tril_mask = torch.tril(torch.ones(c, c, device=q.device, dtype=torch.bool))
    strict_tril = torch.tril(torch.ones(c, c, device=q.device, dtype=torch.bool), diagonal=-1)
    decay_mat = torch.exp(diff.masked_fill(~tril_mask, float("-inf")))
    decay_strict = decay_mat.masked_fill(~strict_tril, 0.0)

    kb = k_c * beta_c.unsqueeze(-1)
    a_mat = torch.matmul(kb, k_c.transpose(-1, -2)) * decay_strict
    eye = torch.eye(c, device=q.device, dtype=q.dtype)
    l_sys = eye + a_mat
    u_mat = torch.linalg.solve_triangular(l_sys, v_c * beta_c.unsqueeze(-1), upper=False, unitriangular=True)
    w_mat = torch.linalg.solve_triangular(l_sys, kb * g_exp.unsqueeze(-1), upper=False, unitriangular=True)
    qk_mat = torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_mat

    g_end = g[:, :, :, -1:]
    decay_to_end = torch.exp(g_end - g)
    chunk_decay = torch.exp(g_end.squeeze(-1))

    state = q.new_zeros(b, h, dh, dh)
    outs = []
    for n in range(n_chunks):
        v_tilde = u_mat[:, :, n] - torch.matmul(w_mat[:, :, n], state)
        o_intra = torch.matmul(qk_mat[:, :, n], v_tilde)
        o_inter = torch.matmul(q_c[:, :, n] * g_exp[:, :, n].unsqueeze(-1), state)
        outs.append(o_intra + o_inter)
        k_end = k_c[:, :, n] * decay_to_end[:, :, n].unsqueeze(-1)
        state = chunk_decay[:, :, n, None, None] * state + torch.matmul(k_end.transpose(-1, -2), v_tilde)

    out = torch.stack(outs, dim=2).reshape(b, h, t_pad, dh).permute(0, 2, 1, 3)[:, :t]
    return out, state


# ---------------------------------------------------------------------------
# Candidate A: PRISM-Classic (Surprise Residual + Bounded Slot Memory)
# ---------------------------------------------------------------------------
class PRISMClassicBlock(nn.Module):
    def __init__(self, dim: int, slots: int = 8, ffn_hidden: int = 42) -> None:
        super().__init__()
        self.dim = dim
        self.slots = slots
        self.n1 = RMSNorm(dim)
        self.local_conv = CausalShortConv(dim, 4)
        self.pred = nn.Linear(dim, dim, bias=False)
        self.write_gate = nn.Linear(dim * 2, 1, bias=True)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.read_gate = nn.Linear(dim, dim, bias=True)
        self.n2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        u = self.local_conv(self.n1(x))
        u_prev = F.pad(u[:, :-1, :], (0, 0, 1, 0))
        residual = u - self.pred(u_prev)
        w_score = torch.sigmoid(self.write_gate(torch.cat([u, residual], dim=-1)))
        q = self.q_proj(u)
        k = F.normalize(self.k_proj(u), dim=-1)
        v = self.v_proj(u)

        eye = torch.eye(self.slots, d, device=u.device, dtype=u.dtype)
        mem_k = eye.unsqueeze(0).expand(b, -1, -1).clone() * 0.1
        mem_v = u.new_zeros(b, self.slots, d)
        outs = []
        scale = d ** -0.5
        for i in range(t):
            ki, vi, qi, wi = k[:, i], v[:, i], q[:, i], w_score[:, i]
            attn_w = F.softmax(torch.bmm(ki.unsqueeze(1), mem_k.transpose(1, 2)) * scale, dim=-1)
            slot_w = attn_w.transpose(1, 2) * wi.unsqueeze(1)
            mem_k = (1.0 - slot_w) * mem_k + slot_w * ki.unsqueeze(1)
            mem_v = (1.0 - slot_w) * mem_v + slot_w * vi.unsqueeze(1)
            r_w = F.softmax(torch.bmm(qi.unsqueeze(1), mem_k.transpose(1, 2)) * scale, dim=-1)
            outs.append(torch.bmm(r_w, mem_v).squeeze(1))
        y = self.out_proj(torch.stack(outs, dim=1)) * torch.sigmoid(self.read_gate(u))
        x = x + y
        return x + self.ffn(self.n2(x))


# ---------------------------------------------------------------------------
# Candidate B: MS-PSN (Multi-Scale Predictive State Network)
# ---------------------------------------------------------------------------
class MultiScaleDeltaBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, ffn_hidden: int = 52) -> None:
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.hd = dim // heads
        self.n1 = RMSNorm(dim)
        self.conv = CausalShortConv(dim, 4)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.decay = nn.Linear(dim, heads, bias=True)
        self.write = nn.Linear(dim, heads, bias=True)
        self.out_gate = nn.Linear(dim, dim, bias=True)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.n2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_hidden)
        with torch.no_grad():
            self.decay.bias.copy_(torch.cat([torch.full((heads // 2,), -0.5), torch.full((heads - heads // 2,), 2.5)]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h, dh = self.heads, self.hd
        u = self.conv(self.n1(x))
        q, k, v = self.qkv(u).chunk(3, dim=-1)
        q = F.normalize(q.view(b, t, h, dh), dim=-1)
        k = F.normalize(k.view(b, t, h, dh), dim=-1)
        v = v.view(b, t, h, dh)
        alpha = torch.sigmoid(self.decay(u))
        beta = torch.sigmoid(self.write(u))
        y, _ = chunk_kram(q, k, v, alpha, beta, chunk_size=16)
        y = self.out_proj(y.reshape(b, t, d)) * torch.sigmoid(self.out_gate(u))
        x = x + y
        return x + self.ffn(self.n2(x))


# ---------------------------------------------------------------------------
# Candidate C: CCSA (Chunk-Compressed Sparse Anchor Attention)
# ---------------------------------------------------------------------------
class CCSABlock(nn.Module):
    def __init__(self, dim: int, q_heads: int = 4, kv_heads: int = 1, window: int = 8, chunk: int = 4, ffn_hidden: int = 60) -> None:
        super().__init__()
        self.dim, self.qh, self.kvh, self.hd = dim, q_heads, kv_heads, dim // q_heads
        self.window, self.chunk = window, chunk
        self.n1 = RMSNorm(dim)
        self.conv = CausalShortConv(dim, 4)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, kv_heads * self.hd, bias=False)
        self.v = nn.Linear(dim, kv_heads * self.hd, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(self.hd)
        self.k_norm = RMSNorm(self.hd)
        self.landmark_k = nn.Linear(kv_heads * self.hd, kv_heads * self.hd, bias=False)
        self.landmark_v = nn.Linear(kv_heads * self.hd, kv_heads * self.hd, bias=False)
        self.v_res_alpha = nn.Parameter(torch.tensor(0.2))
        self.n2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_hidden)

    def forward(self, x: torch.Tensor, v0: torch.Tensor | None = None):
        b, t, d = x.shape
        u = self.conv(self.n1(x))
        pos = torch.arange(t, device=x.device)
        q = self.q_norm(apply_rope(self.q(u).view(b, t, self.qh, self.hd), pos))
        k = self.k_norm(apply_rope(self.k(u).view(b, t, self.kvh, self.hd), pos))
        v = self.v(u).view(b, t, self.kvh, self.hd)
        if v0 is None:
            v0 = v
        else:
            v = v + self.v_res_alpha * v0
        rep = self.qh // self.kvh
        k_rep = k.repeat_interleave(rep, dim=2)
        v_rep = v.repeat_interleave(rep, dim=2)
        idx_q = pos.view(-1, 1)
        idx_k = pos.view(1, -1)
        local_mask = (idx_q >= idx_k) & ((idx_q - idx_k) < self.window)
        scores_local = (torch.einsum("bthd,bshd->bhts", q, k_rep) * (self.hd ** -0.5)).masked_fill(~local_mask[None, None], float("-inf"))
        n_chunks = t // self.chunk
        if n_chunks > 0:
            c_len = n_chunks * self.chunk
            kc = k[:, :c_len].view(b, n_chunks, self.chunk, self.kvh * self.hd).mean(dim=2)
            vc = v[:, :c_len].view(b, n_chunks, self.chunk, self.kvh * self.hd).mean(dim=2)
            kl = self.k_norm(self.landmark_k(kc).view(b, n_chunks, self.kvh, self.hd)).repeat_interleave(rep, dim=2)
            vl = self.landmark_v(vc).view(b, n_chunks, self.kvh, self.hd).repeat_interleave(rep, dim=2)
            chunk_end = (torch.arange(n_chunks, device=x.device) + 1) * self.chunk
            land_mask = idx_q >= chunk_end.view(1, -1)
            scores_land = (torch.einsum("bthd,bchd->bhtc", q, kl) * (self.hd ** -0.5)).masked_fill(~land_mask[None, None], float("-inf"))
            all_scores = torch.cat([scores_local, scores_land], dim=-1)
            all_v = torch.cat([v_rep, vl], dim=1)
        else:
            all_scores, all_v = scores_local, v_rep
        y = torch.einsum("bhts,bshd->bthd", F.softmax(all_scores, dim=-1), all_v)
        x = x + self.o(y.reshape(b, t, d))
        return x + self.ffn(self.n2(x)), v0


# ---------------------------------------------------------------------------
# Candidate D: PRISM-X (Conv-Primed Chunkwise KRAM + Exact QK-Norm GQA Anchor)
# ---------------------------------------------------------------------------
class KRAMBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, ffn_hidden: int = 52) -> None:
        super().__init__()
        self.dim, self.heads, self.hd = dim, heads, dim // heads
        self.n1 = RMSNorm(dim)
        self.conv = CausalShortConv(dim, 4)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.decay = nn.Linear(dim, heads, bias=True)
        self.write = nn.Linear(dim, heads, bias=True)
        self.out_gate = nn.Linear(dim, dim, bias=True)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.q_scale = nn.Parameter(torch.ones(heads, 1))
        self.n2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h, dh = self.heads, self.hd
        u = self.conv(self.n1(x))
        q, k, v = self.qkv(u).chunk(3, dim=-1)
        q = F.normalize(q.view(b, t, h, dh), dim=-1) * self.q_scale.view(1, 1, h, 1)
        k = F.normalize(k.view(b, t, h, dh), dim=-1)
        v = v.view(b, t, h, dh)
        alpha = torch.sigmoid(self.decay(u))
        beta = torch.sigmoid(self.write(u))
        y, _ = chunk_kram(q, k, v, alpha, beta, chunk_size=16)
        y = self.out_proj(y.reshape(b, t, d)) * torch.sigmoid(self.out_gate(u))
        x = x + y
        return x + self.ffn(self.n2(x))


class AnchorGQABlock(nn.Module):
    def __init__(self, dim: int, q_heads: int = 4, kv_heads: int = 1, ffn_hidden: int = 52) -> None:
        super().__init__()
        self.dim, self.qh, self.kvh, self.hd = dim, q_heads, kv_heads, dim // q_heads
        self.n1 = RMSNorm(dim)
        self.conv = CausalShortConv(dim, 4)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, kv_heads * self.hd, bias=False)
        self.v = nn.Linear(dim, kv_heads * self.hd, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(self.hd)
        self.k_norm = RMSNorm(self.hd)
        self.out_gate = nn.Linear(dim, dim, bias=True)
        self.v_res_alpha = nn.Parameter(torch.tensor(0.25))
        self.n2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_hidden)

    def forward(self, x: torch.Tensor, v0: torch.Tensor | None = None):
        b, t, d = x.shape
        u = self.conv(self.n1(x))
        pos = torch.arange(t, device=x.device)
        q = self.q_norm(apply_rope(self.q(u).view(b, t, self.qh, self.hd), pos))
        k = self.k_norm(apply_rope(self.k(u).view(b, t, self.kvh, self.hd), pos))
        v = self.v(u).view(b, t, self.kvh, self.hd)
        if v0 is None:
            v0 = v
        else:
            v = v + self.v_res_alpha * v0
        rep = self.qh // self.kvh
        kr = k.repeat_interleave(rep, dim=2)
        vr = v.repeat_interleave(rep, dim=2)
        scores = torch.einsum("bthd,bshd->bhts", q, kr) * (self.hd ** -0.5)
        mask = torch.ones(t, t, device=x.device, dtype=torch.bool).tril()
        scores = scores.masked_fill(~mask[None, None], float("-inf"))
        y = torch.einsum("bhts,bshd->bthd", scores.softmax(-1), vr).reshape(b, t, d)
        y = self.o(y) * torch.sigmoid(self.out_gate(u))
        x = x + y
        return x + self.ffn(self.n2(x)), v0


# ---------------------------------------------------------------------------
# Candidate E: CL-AdaGQA (Cross-Layer KV-Shared + Token-Adaptive FFN)
# ---------------------------------------------------------------------------
class CLAdaGQABlock(nn.Module):
    def __init__(self, dim: int, q_heads: int = 4, kv_heads: int = 1, ffn_core: int = 34, ffn_exp: int = 30, produce_kv: bool = True) -> None:
        super().__init__()
        self.dim, self.qh, self.kvh, self.hd, self.produce_kv = dim, q_heads, kv_heads, dim // q_heads, produce_kv
        self.n1 = RMSNorm(dim)
        self.conv = CausalShortConv(dim, 4)
        self.q = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(self.hd)
        if produce_kv:
            self.k = nn.Linear(dim, kv_heads * self.hd, bias=False)
            self.v = nn.Linear(dim, kv_heads * self.hd, bias=False)
            self.k_norm = RMSNorm(self.hd)
        self.o = nn.Linear(dim, dim, bias=False)
        self.out_gate = nn.Linear(dim, dim, bias=True)
        self.n2 = RMSNorm(dim)
        self.core_ffn = SwiGLU(dim, ffn_core)
        self.exp_ffn = SwiGLU(dim, ffn_exp)
        self.diff_gate = nn.Linear(dim, 1, bias=True)

    def forward(self, x: torch.Tensor, shared_kv=None):
        b, t, d = x.shape
        u = self.conv(self.n1(x))
        pos = torch.arange(t, device=x.device)
        q = self.q_norm(apply_rope(self.q(u).view(b, t, self.qh, self.hd), pos))
        if self.produce_kv:
            k = self.k_norm(apply_rope(self.k(u).view(b, t, self.kvh, self.hd), pos))
            v = self.v(u).view(b, t, self.kvh, self.hd)
            shared_kv = (k, v)
        else:
            k, v = shared_kv
        rep = self.qh // self.kvh
        kr = k.repeat_interleave(rep, dim=2)
        vr = v.repeat_interleave(rep, dim=2)
        scores = torch.einsum("bthd,bshd->bhts", q, kr) * (self.hd ** -0.5)
        mask = torch.ones(t, t, device=x.device, dtype=torch.bool).tril()
        scores = scores.masked_fill(~mask[None, None], float("-inf"))
        y = torch.einsum("bhts,bshd->bthd", scores.softmax(-1), vr).reshape(b, t, d)
        y = self.o(y) * torch.sigmoid(self.out_gate(u))
        x = x + y
        z = self.n2(x)
        gamma = torch.sigmoid(self.diff_gate(z))
        return x + self.core_ffn(z) + gamma * self.exp_ffn(z), shared_kv


class CandidateLM(nn.Module):
    def __init__(self, name: str, vocab_size: int = 64, d_model: int = 32, layers: int = 4) -> None:
        super().__init__()
        self.name = name
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.norm = RMSNorm(d_model)
        if name == "prism_classic":
            self.blocks = nn.ModuleList([PRISMClassicBlock(d_model, slots=8, ffn_hidden=42) for _ in range(layers)])
        elif name == "ms_psn":
            self.blocks = nn.ModuleList([MultiScaleDeltaBlock(d_model, heads=4, ffn_hidden=52) for _ in range(layers)])
        elif name == "ccsa":
            self.blocks = nn.ModuleList([CCSABlock(d_model, q_heads=4, kv_heads=1, window=8, chunk=4, ffn_hidden=60) for _ in range(layers)])
        elif name == "prism_x":
            self.blocks = nn.ModuleList([
                KRAMBlock(d_model, heads=4, ffn_hidden=52),
                KRAMBlock(d_model, heads=4, ffn_hidden=52),
                KRAMBlock(d_model, heads=4, ffn_hidden=52),
                AnchorGQABlock(d_model, q_heads=4, kv_heads=1, ffn_hidden=52),
            ])
        elif name == "cl_adagqa":
            self.blocks = nn.ModuleList([
                CLAdaGQABlock(d_model, q_heads=4, kv_heads=1, ffn_core=34, ffn_exp=30, produce_kv=True),
                CLAdaGQABlock(d_model, q_heads=4, kv_heads=1, ffn_core=34, ffn_exp=30, produce_kv=False),
                CLAdaGQABlock(d_model, q_heads=4, kv_heads=1, ffn_core=34, ffn_exp=30, produce_kv=True),
                CLAdaGQABlock(d_model, q_heads=4, kv_heads=1, ffn_core=34, ffn_exp=30, produce_kv=False),
            ])
        else:
            raise ValueError(name)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embedding(tokens)
        v0 = None
        shared_kv = None
        for b in self.blocks:
            if isinstance(b, (CCSABlock, AnchorGQABlock)):
                x, v0 = b(x, v0)
            elif isinstance(b, CLAdaGQABlock):
                x, shared_kv = b(x, shared_kv)
            else:
                x = b(x)
        return F.linear(self.norm(x), self.embedding.weight)


def make_candidate(name: str, vocab: int = 64) -> nn.Module:
    if name == "gqa_control":
        return GQATransformer(GQAConfig(vocab_size=vocab, d_model=32, layers=4, query_heads=4, kv_heads=1, ffn_hidden=64, max_context=256, backend="math"))
    return CandidateLM(name, vocab_size=vocab, d_model=32, layers=4)


def verify_strict_causality(model: nn.Module, vocab: int = 64, seq_len: int = 33) -> bool:
    model.eval()
    g = torch.Generator().manual_seed(123)
    x = torch.randint(0, vocab, (2, seq_len), generator=g)
    with torch.no_grad():
        base = model(x)
        for pos in [0, 3, 15, 16, 24, seq_len - 2]:
            z = x.clone()
            z[:, pos + 1 :] = (z[:, pos + 1 :] + 13) % vocab
            out = model(z)
            if not torch.allclose(base[:, : pos + 1], out[:, : pos + 1], atol=1e-5, rtol=1e-4):
                return False
    return True


def synthetic_lm_batch(batch: int, length: int, vocab: int, g: torch.Generator) -> torch.Tensor:
    x = torch.zeros((batch, length), dtype=torch.long)
    for b in range(batch):
        keys = torch.randint(4, 24, (3,), generator=g)
        vals = torch.randint(24, vocab, (3,), generator=g)
        pos = 0
        for k, v in zip(keys, vals):
            x[b, pos : pos + 3] = torch.tensor([int(k), int(v), SEP])
            pos += 3
        state = int(torch.randint(4, vocab, (1,), generator=g))
        while pos < length:
            r = float(torch.rand(1, generator=g))
            if r < 0.18 and pos + 2 <= length:
                idx = int(torch.randint(3, (1,), generator=g))
                x[b, pos] = keys[idx]
                x[b, pos + 1] = vals[idx]
                pos += 2
            else:
                nxt = 4 + ((state * 5 + 7 + (0 if r < 0.7 else int(torch.randint(1, 5, (1,), generator=g)))) % (vocab - 4))
                x[b, pos] = nxt
                state = nxt
                pos += 1
    return x


def delayed_copy_batch(batch: int, length: int, vocab: int, g: torch.Generator) -> torch.Tensor:
    a = torch.randint(4, vocab, (batch, length // 2), generator=g)
    return torch.cat((a, a), dim=1)


def run_trial(name: str, task: str, seed: int, steps: int, batch: int = 12, lr: float = 3e-3) -> dict:
    torch.set_num_threads(4)
    random.seed(seed)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    vocab = 64
    model = make_candidate(name, vocab=vocab)
    n_params = parameter_count(model)
    causal_ok = verify_strict_causality(model, vocab=vocab, seq_len=33)
    assert causal_ok, f"Causality check failed for {name}"

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    t0 = time.perf_counter()
    losses = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        if task == "copy":
            x = delayed_copy_batch(batch, 32, vocab, g)
            loss = next_token_loss(model(x), x)
        elif task == "assoc":
            b_data = unique_associative(batch, 4, 4, 8, vocab, g)
            loss = answer_loss(model(b_data.tokens), b_data)
        elif task == "collision":
            b_data = unique_associative(batch, 4, 4, 8, vocab, g, collision=True)
            loss = answer_loss(model(b_data.tokens), b_data)
        elif task == "lm":
            x = synthetic_lm_batch(batch, 64, vocab, g)
            loss = next_token_loss(model(x), x)
        else:
            raise ValueError(task)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
    elapsed = time.perf_counter() - t0

    model.eval()
    eval_g = torch.Generator().manual_seed(900000 + seed)
    metrics = []
    with torch.no_grad():
        for _ in range(16):
            if task == "copy":
                x = delayed_copy_batch(batch, 32, vocab, eval_g)
                z = model(x)
                metrics.append(float((z[:, 15:-1].argmax(-1) == x[:, 16:]).float().mean()))
            elif task == "assoc":
                b_data = unique_associative(batch, 4, 4, 8, vocab, eval_g)
                metrics.append(answer_accuracy(model(b_data.tokens), b_data))
            elif task == "collision":
                b_data = unique_associative(batch, 4, 4, 8, vocab, eval_g, collision=True)
                metrics.append(answer_accuracy(model(b_data.tokens), b_data))
            elif task == "lm":
                x = synthetic_lm_batch(batch, 64, vocab, eval_g)
                metrics.append(float(next_token_loss(model(x), x)))
    score = sum(metrics) / len(metrics)
    res = {
        "model": name,
        "task": task,
        "seed": seed,
        "params": n_params,
        "causal_ok": causal_ok,
        "steps": steps,
        "seconds": round(elapsed, 3),
        "train_loss_last50": round(sum(losses[-50:]) / 50.0, 4),
        "eval_metric_name": "eval_loss" if task == "lm" else "eval_acc",
        "eval_metric": round(score, 4),
    }
    del model, opt
    gc.collect()
    return res


def main() -> None:
    models = ["gqa_control", "prism_classic", "ms_psn", "ccsa", "prism_x", "cl_adagqa"]
    tasks = [("copy", 450), ("assoc", 600), ("collision", 600), ("lm", 450)]
    seeds = [0, 1]
    out_csv = ROOT / "experiments" / "results" / "phase2_candidate_bakeoff.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["model", "task", "seed", "params", "causal_ok", "steps", "seconds", "train_loss_last50", "eval_metric_name", "eval_metric"]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        f.flush()
        for task, steps in tasks:
            for name in models:
                # Cap prism_classic at 300 steps on lm because sequential slot loop is O(T) unparallelizable
                run_steps = min(steps, 300) if (name == "prism_classic" and task == "lm") else steps
                for seed in seeds:
                    r = run_trial(name, task, seed, steps=run_steps)
                    w.writerow(r)
                    f.flush()
                    print(json.dumps(r), flush=True)
    print(f"Finished Phase II bakeoff -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
