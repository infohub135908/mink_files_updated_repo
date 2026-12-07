"""Building blocks for MINK-PRAXIS (PRISM-2).

Defines:
  - KRAMBlock: Chunkwise Key-Residual Associative Memory + KeyCtx + SwiGLU
  - AnchorGQABlock: Exact Causal GQA+RoPE Anchor (KV-producing or KV-shared)
    with Scaled QK-RMSNorm, Cross-Layer Anchor Value Residual, and SwiGLU
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from src.operations.kram_ops import (
    LowRankKeyContext,
    RMSNorm,
    SwiGLU,
    apply_rope,
    chunk_kram,
    sequential_kram,
)

AttentionBackend = Literal["math", "sdpa", "flash_attn"]


@dataclass
class KRAMLayerState:
    """Streaming state for a KRAMBlock."""
    matrix_state: Tensor  # [B, H, dh, dh]
    prev_u: Tensor        # [B, 1, d]


@dataclass
class AnchorLayerState:
    """Streaming state for an AnchorGQABlock."""
    prev_u: Tensor               # [B, 1, d]
    kv_cache: Optional[Tuple[Tensor, Tensor]]  # (K:[B, T_past, Hkv, dh], V:[B, T_past, Hkv, dh])


class KRAMBlock(nn.Module):
    """Key-Residual Associative Memory block with strictly causal KeyCtx & SwiGLU."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_hidden: int,
        ctx_rank: int,
        chunk_size: int = 16,
        use_key_ctx: bool = True,
        use_delta_rule: bool = True,
        use_head_gate: bool = False,
        use_sequential_ref: bool = False,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.chunk_size = chunk_size
        self.use_key_ctx = use_key_ctx
        self.use_delta_rule = use_delta_rule
        self.use_head_gate = use_head_gate
        self.use_sequential_ref = use_sequential_ref

        self.n1 = RMSNorm(d_model)
        self.ctx = LowRankKeyContext(d_model, d_model, d_model, rank=ctx_rank) if use_key_ctx else None
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.decay = nn.Linear(d_model, num_heads, bias=True)
        self.write = nn.Linear(d_model, num_heads, bias=True)
        nn.init.constant_(self.decay.bias, 2.0)
        nn.init.constant_(self.write.bias, 0.5)
        self.q_scale = nn.Parameter(torch.full((num_heads, 1), 1.5))
        if use_head_gate:
            self.head_gate = nn.Linear(d_model, num_heads, bias=True)
            nn.init.constant_(self.head_gate.bias, 2.0)
        else:
            self.head_gate = None
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.n2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_hidden)

    def forward(
        self,
        x: Tensor,
        state: Optional[KRAMLayerState] = None,
    ) -> Tuple[Tensor, KRAMLayerState]:
        b, t, d = x.shape
        h, dh = self.num_heads, self.head_dim
        u = self.n1(x)

        prev_u = None if state is None else state.prev_u
        if self.ctx is not None:
            dq, dk, next_prev_u = self.ctx(u, prev_u=prev_u)
        else:
            dq = dk = None
            next_prev_u = u[:, -1:, :] if t > 0 else (prev_u if prev_u is not None else u.new_zeros(b, 1, d))

        q_raw, k_raw, v_raw = self.qkv(u).chunk(3, dim=-1)
        if dq is not None:
            q_raw = q_raw + dq
        if dk is not None:
            k_raw = k_raw + dk

        q = F.normalize(q_raw.view(b, t, h, dh), dim=-1) * self.q_scale.view(1, 1, h, 1)
        k = F.normalize(k_raw.view(b, t, h, dh), dim=-1)
        v = v_raw.view(b, t, h, dh)

        alpha = torch.sigmoid(self.decay(u))
        beta = torch.sigmoid(self.write(u))

        init_mat = None if state is None else state.matrix_state
        if self.use_sequential_ref:
            y, next_mat = sequential_kram(
                q, k, v, alpha, beta, initial_state=init_mat, use_delta_rule=self.use_delta_rule
            )
        else:
            y, next_mat = chunk_kram(
                q, k, v, alpha, beta, chunk_size=self.chunk_size,
                initial_state=init_mat, use_delta_rule=self.use_delta_rule
            )

        if self.head_gate is not None:
            g = torch.sigmoid(self.head_gate(u)).unsqueeze(-1)  # [B, T, H, 1]
            y = y * g

        x = x + self.out_proj(y.reshape(b, t, d))
        x = x + self.ffn(self.n2(x))
        return x, KRAMLayerState(matrix_state=next_mat, prev_u=next_prev_u)


class AnchorGQABlock(nn.Module):
    """Exact Causal GQA+RoPE Anchor block (KV-producing or KV-shared)."""

    def __init__(
        self,
        d_model: int,
        query_heads: int,
        kv_heads: int,
        ffn_hidden: int,
        ctx_rank: int,
        produce_kv: bool = True,
        use_key_ctx: bool = True,
        use_qk_norm: bool = True,
        use_v_res: bool = True,
        is_first_anchor: bool = False,
        backend: AttentionBackend = "math",
    ) -> None:
        super().__init__()
        if d_model % query_heads != 0 or query_heads % kv_heads != 0:
            raise ValueError("invalid GQA head configuration")
        self.d_model = d_model
        self.query_heads = query_heads
        self.kv_heads = kv_heads
        self.head_dim = d_model // query_heads
        self.produce_kv = produce_kv
        self.use_key_ctx = use_key_ctx
        self.use_qk_norm = use_qk_norm
        self.use_v_res = use_v_res
        self.is_first_anchor = is_first_anchor
        self.backend = backend

        kv_dim = kv_heads * self.head_dim
        self.n1 = RMSNorm(d_model)
        self.ctx = (
            LowRankKeyContext(d_model, d_model, kv_dim if produce_kv else None, rank=ctx_rank)
            if use_key_ctx else None
        )
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim) if use_qk_norm else None

        if produce_kv:
            self.k = nn.Linear(d_model, kv_dim, bias=False)
            self.v = nn.Linear(d_model, kv_dim, bias=False)
            self.k_norm = RMSNorm(self.head_dim) if use_qk_norm else None
            if use_v_res and not is_first_anchor:
                self.v_res_lambda = nn.Parameter(torch.zeros(kv_heads))
            else:
                self.v_res_lambda = None
        else:
            self.k = None
            self.v = None
            self.k_norm = None
            self.v_res_lambda = None

        if use_qk_norm:
            self.logit_scale = nn.Parameter(torch.full((query_heads, 1, 1), 1.2))
        else:
            self.logit_scale = None

        self.o = nn.Linear(d_model, d_model, bias=False)
        self.n2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_hidden)

    def _attend_math(self, q: Tensor, k: Tensor, v: Tensor, pos_offset: int) -> Tensor:
        b, t_q, hq, dh = q.shape
        t_k = k.shape[1]
        rep = hq // self.kv_heads
        kr = k.repeat_interleave(rep, dim=2)
        vr = v.repeat_interleave(rep, dim=2)
        scores = torch.einsum("bthd,bshd->bhts", q, kr) * (dh ** -0.5)
        if self.logit_scale is not None:
            scores = scores * self.logit_scale.exp().view(1, hq, 1, 1)
        q_pos = torch.arange(pos_offset, pos_offset + t_q, device=q.device).view(-1, 1)
        k_pos = torch.arange(0, t_k, device=q.device).view(1, -1)
        mask = q_pos >= k_pos
        scores = scores.masked_fill(~mask[None, None], float("-inf"))
        return torch.einsum("bhts,bshd->bthd", scores.softmax(-1), vr)

    def forward(
        self,
        x: Tensor,
        shared_kv: Optional[Tuple[Tensor, Tensor]] = None,
        v_anchor0: Optional[Tensor] = None,
        state: Optional[AnchorLayerState] = None,
        pos_offset: int = 0,
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor], Optional[Tensor], AnchorLayerState]:
        b, t, d = x.shape
        u = self.n1(x)
        prev_u = None if state is None else state.prev_u

        if self.ctx is not None:
            dq, dk, next_prev_u = self.ctx(u, prev_u=prev_u)
        else:
            dq = dk = None
            next_prev_u = u[:, -1:, :] if t > 0 else (prev_u if prev_u is not None else u.new_zeros(b, 1, d))

        pos = torch.arange(pos_offset, pos_offset + t, device=x.device)
        q_in = self.q(u) + (dq if dq is not None else 0)
        q = apply_rope(q_in.view(b, t, self.query_heads, self.head_dim), pos)
        if self.q_norm is not None:
            q = self.q_norm(q)

        if self.produce_kv:
            k_in = self.k(u) + (dk if dk is not None else 0)
            k_new = apply_rope(k_in.view(b, t, self.kv_heads, self.head_dim), pos)
            if self.k_norm is not None:
                k_new = self.k_norm(k_new)
            v_new = self.v(u).view(b, t, self.kv_heads, self.head_dim)

            if self.use_v_res:
                if v_anchor0 is None:
                    v_anchor0 = v_new
                elif self.v_res_lambda is not None:
                    v_new = v_new + self.v_res_lambda.view(1, 1, self.kv_heads, 1) * v_anchor0

            if state is not None and state.kv_cache is not None:
                k_past, v_past = state.kv_cache
                k_full = torch.cat((k_past, k_new), dim=1)
                v_full = torch.cat((v_past, v_new), dim=1)
            else:
                k_full, v_full = k_new, v_new
            shared_kv = (k_full, v_full)
            next_kv_cache = (k_full, v_full)
        else:
            if shared_kv is None:
                raise ValueError("KV-shared AnchorGQA block requires shared_kv from preceding Anchor-KV block")
            k_full, v_full = shared_kv
            next_kv_cache = None

        if self.backend == "math":
            y = self._attend_math(q, k_full, v_full, pos_offset=pos_offset)
        elif self.backend == "sdpa":
            if pos_offset != 0:
                # Use explicit math mask when streaming with pos_offset > 0 for exact parity
                y = self._attend_math(q, k_full, v_full, pos_offset=pos_offset)
            else:
                scale = (self.head_dim ** -0.5)
                if self.logit_scale is not None:
                    # Incorporate per-head logit_scale cleanly into q for SDPA
                    q_scaled = q * self.logit_scale.exp().view(1, 1, self.query_heads, 1)
                else:
                    q_scaled = q
                y = F.scaled_dot_product_attention(
                    q_scaled.transpose(1, 2),
                    k_full.transpose(1, 2),
                    v_full.transpose(1, 2),
                    is_causal=True,
                    enable_gqa=True,
                    scale=scale,
                ).transpose(1, 2)
        else:
            try:
                from flash_attn import flash_attn_func
            except ImportError as e:
                raise RuntimeError("FlashAttention requested but flash_attn is unavailable; refusing fallback") from e
            scale = (self.head_dim ** -0.5)
            q_fa = q * self.logit_scale.exp().view(1, 1, self.query_heads, 1) if self.logit_scale is not None else q
            y = flash_attn_func(q_fa, k_full, v_full, softmax_scale=scale, causal=True)

        x = x + self.o(y.reshape(b, t, d))
        x = x + self.ffn(self.n2(x))
        return x, shared_kv, v_anchor0, AnchorLayerState(prev_u=next_prev_u, kv_cache=next_kv_cache)
