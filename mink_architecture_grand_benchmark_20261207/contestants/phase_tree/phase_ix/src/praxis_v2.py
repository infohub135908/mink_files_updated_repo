"""Phase IX Refined MINK-PRAXIS Variants (isolated from Phase VIII baseline).

Preserves Phase VIII PRAXISModel untouched while allowing single-factor
experiments on:
  - per-head KRAM output RMSNorm (prevents KRAM_0 from swamping x_0 by 10x-32x)
  - KRAM learned output gating & residual scaling
  - adaptive / sharper Anchor logit scaling
  - macro-block ordering & KRAM write selectivity (surprise/conflict gate)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import List, Literal, Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from src.memory.praxis_blocks import AnchorLayerState, AttentionBackend, KRAMLayerState
from src.model.praxis_model import PRAXISState
from src.operations.kram_ops import (
    LowRankKeyContext,
    RMSNorm,
    SwiGLU,
    apply_rope,
    chunk_kram,
)

BlockKind = Literal["kram", "anchor_kv", "anchor_shared"]


@dataclass
class PRAXISV2Config:
    vocab_size: int = 64
    d_model: int = 32
    layers: int = 4
    query_heads: int = 4
    kv_heads: int = 1
    ffn_hidden: int = 43
    ffn_hidden_shared: int = 46
    ctx_rank: int = 16
    chunk_size: int = 16
    max_context: int = 512
    backend: AttentionBackend = "math"
    schedule: Tuple[BlockKind, ...] = ("anchor_kv", "anchor_shared", "kram", "kram")

    # Phase IX controlled refinement flags
    use_kram_onorm: bool = True
    use_kram_out_gate: bool = True
    kram_out_gate_bias: float = 0.0
    kram_residual_scale_init: float = 0.25  # bounds KRAM residual magnitude in multi-block stacks
    anchor_logit_scale_init: float = 1.5
    use_anchor_diff_gate: bool = False  # optional distractor-suppressing output gate on Anchor
    use_v_res: bool = True
    use_key_ctx: bool = True
    use_qk_norm: bool = True

    def validate(self) -> None:
        if self.d_model % self.query_heads != 0 or self.query_heads % self.kv_heads != 0:
            raise ValueError("invalid head divisibility")
        if (self.d_model // self.query_heads) % 2 != 0:
            raise ValueError("head_dim must be even")
        if self.layers <= 0 or self.layers % len(self.schedule) != 0:
            raise ValueError("layers must be a positive multiple of schedule length")

    def full_schedule(self) -> Tuple[BlockKind, ...]:
        self.validate()
        return self.schedule * (self.layers // len(self.schedule))

    def to_json(self, path: Path) -> None:
        d = asdict(self)
        d["schedule"] = list(self.schedule)
        path.write_text(json.dumps(d, indent=2), encoding="utf-8")


class KRAMBlockV2(nn.Module):
    """KRAM with per-head output RMSNorm + bounded output gate to prevent residual swamping."""

    def __init__(self, c: PRAXISV2Config) -> None:
        super().__init__()
        d = c.d_model
        h = c.query_heads
        dh = d // h
        self.d_model, self.num_heads, self.head_dim = d, h, dh
        self.chunk_size = c.chunk_size
        self.use_kram_onorm = c.use_kram_onorm
        self.use_kram_out_gate = c.use_kram_out_gate

        self.n1 = RMSNorm(d)
        self.ctx = LowRankKeyContext(d, d, d, rank=c.ctx_rank) if c.use_key_ctx else None
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.decay = nn.Linear(d, h, bias=True)
        self.write = nn.Linear(d, h, bias=True)
        nn.init.constant_(self.decay.bias, 2.0)
        nn.init.constant_(self.write.bias, 0.0)
        self.q_scale = nn.Parameter(torch.full((h, 1), 1.5))
        self.o_norm = RMSNorm(dh) if c.use_kram_onorm else None
        if c.use_kram_out_gate:
            self.out_gate = nn.Linear(d, h, bias=True)
            nn.init.constant_(self.out_gate.bias, c.kram_out_gate_bias)
        else:
            self.out_gate = None
        self.res_scale = nn.Parameter(torch.full((1, 1, d), c.kram_residual_scale_init))
        self.out_proj = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.ffn = SwiGLU(d, c.ffn_hidden)

    def forward(self, x: Tensor, state: Optional[KRAMLayerState] = None) -> Tuple[Tensor, KRAMLayerState]:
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
        y, next_mat = chunk_kram(q, k, v, alpha, beta, chunk_size=self.chunk_size, initial_state=init_mat)
        if self.o_norm is not None:
            y = self.o_norm(y)
        if self.out_gate is not None:
            y = y * torch.sigmoid(self.out_gate(u)).unsqueeze(-1)
        x = x + self.res_scale * self.out_proj(y.reshape(b, t, d))
        x = x + self.ffn(self.n2(x))
        return x, KRAMLayerState(matrix_state=next_mat, prev_u=next_prev_u)


class AnchorGQABlockV2(nn.Module):
    def __init__(self, c: PRAXISV2Config, produce_kv: bool, is_first_anchor: bool) -> None:
        super().__init__()
        d, hq, hkv = c.d_model, c.query_heads, c.kv_heads
        dh = d // hq
        kv_dim = hkv * dh
        self.d_model, self.query_heads, self.kv_heads, self.head_dim = d, hq, hkv, dh
        self.produce_kv = produce_kv
        self.use_v_res = c.use_v_res
        self.backend = c.backend

        self.n1 = RMSNorm(d)
        self.ctx = LowRankKeyContext(d, d, kv_dim if produce_kv else None, rank=c.ctx_rank) if c.use_key_ctx else None
        self.q = nn.Linear(d, d, bias=False)
        self.q_norm = RMSNorm(dh) if c.use_qk_norm else None
        if produce_kv:
            self.k = nn.Linear(d, kv_dim, bias=False)
            self.v = nn.Linear(d, kv_dim, bias=False)
            self.k_norm = RMSNorm(dh) if c.use_qk_norm else None
            self.v_res_lambda = nn.Parameter(torch.zeros(hkv)) if (c.use_v_res and not is_first_anchor) else None
        else:
            self.k = self.v = self.k_norm = self.v_res_lambda = None

        self.logit_scale = nn.Parameter(torch.full((hq, 1, 1), c.anchor_logit_scale_init)) if c.use_qk_norm else None
        self.out_gate = nn.Linear(d, hq, bias=True) if c.use_anchor_diff_gate else None
        if self.out_gate is not None:
            nn.init.constant_(self.out_gate.bias, 2.0)
        self.o = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.ffn = SwiGLU(d, c.ffn_hidden if produce_kv else c.ffn_hidden_shared)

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
                k_full = torch.cat((state.kv_cache[0], k_new), dim=1)
                v_full = torch.cat((state.kv_cache[1], v_new), dim=1)
            else:
                k_full, v_full = k_new, v_new
            shared_kv = (k_full, v_full)
            next_kv_cache = (k_full, v_full)
        else:
            if shared_kv is None:
                raise ValueError("shared_kv missing")
            k_full, v_full = shared_kv
            next_kv_cache = None

        rep = self.query_heads // self.kv_heads
        kr = k_full.repeat_interleave(rep, dim=2)
        vr = v_full.repeat_interleave(rep, dim=2)
        scores = torch.einsum("bthd,bshd->bhts", q, kr) * (self.head_dim ** -0.5)
        if self.logit_scale is not None:
            scores = scores * self.logit_scale.exp().view(1, self.query_heads, 1, 1)
        q_pos = torch.arange(pos_offset, pos_offset + t, device=q.device).view(-1, 1)
        k_pos = torch.arange(0, k_full.shape[1], device=q.device).view(1, -1)
        mask = q_pos >= k_pos
        scores = scores.masked_fill(~mask[None, None], float("-inf"))
        y = torch.einsum("bhts,bshd->bthd", scores.softmax(-1), vr)
        if self.out_gate is not None:
            y = y * torch.sigmoid(self.out_gate(u)).unsqueeze(-1)
        x = x + self.o(y.reshape(b, t, d))
        x = x + self.ffn(self.n2(x))
        return x, shared_kv, v_anchor0, AnchorLayerState(prev_u=next_prev_u, kv_cache=next_kv_cache)


class PRAXISV2Model(nn.Module):
    def __init__(self, config: PRAXISV2Config) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        blocks: List[nn.Module] = []
        first_anchor = False
        for kind in config.full_schedule():
            if kind == "kram":
                blocks.append(KRAMBlockV2(config))
            elif kind == "anchor_kv":
                blocks.append(AnchorGQABlockV2(config, produce_kv=True, is_first_anchor=not first_anchor))
                first_anchor = True
            else:
                blocks.append(AnchorGQABlockV2(config, produce_kv=False, is_first_anchor=False))
        self.blocks = nn.ModuleList(blocks)
        self.norm = RMSNorm(config.d_model)
        self._init_weights()

    def _init_weights(self) -> None:
        std = 1.0 / (self.config.d_model ** 0.5)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=std)
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.bias is not None and "decay" not in name and "write" not in name and "out_gate" not in name:
                    nn.init.zeros_(mod.bias)

    def _validate_tokens(self, tokens: Tensor, pos_offset: int = 0) -> None:
        if tokens.ndim != 2 or tokens.dtype != torch.long:
            raise ValueError("tokens must be rank-2 torch.long")
        if pos_offset + tokens.shape[1] > self.config.max_context:
            raise ValueError("context exceeds max_context")
        if tokens.numel():
            if int(tokens.min().item()) < 0 or int(tokens.max().item()) >= self.config.vocab_size:
                raise ValueError("token IDs out of range")

    def forward_with_state(self, tokens: Tensor, state: Optional[PRAXISState] = None) -> Tuple[Tensor, PRAXISState]:
        pos_offset = 0 if state is None else state.pos_offset
        self._validate_tokens(tokens, pos_offset=pos_offset)
        x = self.embedding(tokens)
        shared_kv = None
        v_anchor0 = None if state is None else state.v_anchor0
        next_states = []
        for idx, block in enumerate(self.blocks):
            ls = None if state is None else state.layer_states[idx]
            if isinstance(block, KRAMBlockV2):
                x, ns = block(x, state=ls)
                next_states.append(ns)
            else:
                x, shared_kv, v_anchor0, ns = block(x, shared_kv=shared_kv, v_anchor0=v_anchor0, state=ls, pos_offset=pos_offset)
                next_states.append(ns)
        logits = F.linear(self.norm(x), self.embedding.weight)
        return logits, PRAXISState(layer_states=next_states, v_anchor0=v_anchor0, pos_offset=pos_offset + tokens.shape[1])

    def forward(self, tokens: Tensor) -> Tensor:
        logits, _ = self.forward_with_state(tokens, state=None)
        return logits
