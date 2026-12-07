"""Phase X candidate PRAXIS-V3.

This is deliberately isolated from frozen Phase IX.  It changes exactly two
audited mechanisms: streaming Anchor value-residual ownership and KRAM read
gating.  It is not a production replacement.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from phase_ix.src.praxis_v2 import KRAMBlockV2, PRAXISV2Config, PRAXISV2Model
from src.memory.praxis_blocks import KRAMLayerState
from src.operations.kram_ops import chunk_kram


@dataclass
class PRAXISV3Config(PRAXISV2Config):
    """V2-compatible configuration with an evidence-aware KRAM read gate."""

    kram_confidence_gain_init: float = 1.0


class KRAMBlockV3(KRAMBlockV2):
    """V2 KRAM with a gate that can observe the retrieved-memory energy.

    V2 gates only from ``u_t``, before its memory read.  V3 keeps the same
    bounded residual route but adds ``gain_h log(1 + RMS(y_{t,h}))`` to the
    gate logit, allowing a strong retrieved vector to remain visible.
    """

    def __init__(self, c: PRAXISV3Config) -> None:
        super().__init__(c)
        self.confidence_gain = nn.Parameter(
            torch.full((self.num_heads,), c.kram_confidence_gain_init)
        )

    def forward(self, x: Tensor, state: Optional[KRAMLayerState] = None) -> Tuple[Tensor, KRAMLayerState]:
        b, t, d = x.shape
        h, dh = self.num_heads, self.head_dim
        u = self.n1(x)
        prev_u = None if state is None else state.prev_u
        if self.ctx is not None:
            dq, dk, next_prev_u = self.ctx(u, prev_u=prev_u)
        else:
            dq = dk = None
            next_prev_u = u[:, -1:, :] if t else (prev_u if prev_u is not None else u.new_zeros(b, 1, d))
        q_raw, k_raw, v_raw = self.qkv(u).chunk(3, dim=-1)
        q_raw = q_raw + (dq if dq is not None else 0)
        k_raw = k_raw + (dk if dk is not None else 0)
        q = F.normalize(q_raw.view(b, t, h, dh), dim=-1) * self.q_scale.view(1, 1, h, 1)
        k = F.normalize(k_raw.view(b, t, h, dh), dim=-1)
        v = v_raw.view(b, t, h, dh)
        alpha, beta = torch.sigmoid(self.decay(u)), torch.sigmoid(self.write(u))
        y, next_mat = chunk_kram(q, k, v, alpha, beta, chunk_size=self.chunk_size,
                                 initial_state=None if state is None else state.matrix_state)
        evidence = torch.log1p(y.float().square().mean(-1).add(1e-8).sqrt()).to(y.dtype)
        # Diagnostics only; detached so retaining these values cannot alter the
        # training graph.  Phase X.1 aggregates them after held-out evaluation.
        self.last_raw_read_rms = y.detach().float().square().mean(-1).sqrt()
        if self.o_norm is not None:
            y = self.o_norm(y)
        if self.out_gate is not None:
            gate = torch.sigmoid(self.out_gate(u) + evidence * self.confidence_gain.view(1, 1, h))
            self.last_gate = gate.detach()
            y = y * gate.unsqueeze(-1)
        x = x + self.res_scale * self.out_proj(y.reshape(b, t, d))
        x = x + self.ffn(self.n2(x))
        return x, KRAMLayerState(matrix_state=next_mat, prev_u=next_prev_u)


class PRAXISV3Model(PRAXISV2Model):
    """V3 candidate whose per-chunk value residual is never carried in state."""

    def __init__(self, config: PRAXISV3Config) -> None:
        super().__init__(config)
        self.config = config
        self.blocks = nn.ModuleList([
            KRAMBlockV3(config) if isinstance(block, KRAMBlockV2) else block
            for block in self.blocks
        ])
        self._init_weights()

    def forward_with_state(self, tokens: Tensor, state=None):
        # v_anchor0 is an intra-forward tensor, not a cross-chunk cache.  The
        # layer KV states and predecessor context still carry across chunks.
        if state is not None:
            state = state.__class__(layer_states=state.layer_states, v_anchor0=None, pos_offset=state.pos_offset)
        return super().forward_with_state(tokens, state=state)
