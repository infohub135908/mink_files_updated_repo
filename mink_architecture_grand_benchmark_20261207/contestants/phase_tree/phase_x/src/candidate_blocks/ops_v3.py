"""Modular Candidate Building Blocks for Phase X PRAXIS-V3 Research.

Isolates clean mathematical hypotheses for controlled ablation:
  - SoftBoundedRMSNorm: preserves near-zero empty-memory reads (no noise inflation)
    while strictly bounding high-energy reads at unit RMS.
  - MultiTapKeyContext: strictly causal 1-tap or 2-tap predecessor projection
    into Q/K (resolves 2-token conditional bindings).
  - Decoupled KRAM (GDN-2 inspired) + multi-timescale per-head decay bias spectrum
    (Integral DeltaNet inspired) using exact generalized WY chunkwise ops.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from src.operations.kram_ops import RMSNorm, SwiGLU, apply_rope
from phase_x.src.reference_implementations.kram_generalized import (
    chunk_kram_generalized,
    sequential_kram_generalized,
)


class SoftBoundedRMSNorm(nn.Module):
    """Bounded normalization y * gamma / sqrt(1 + mean(y^2)).

    Unlike RMSNorm(y) which blows up empty/near-zero memory reads by 1/rms(y),
    SoftBoundedRMSNorm leaves ||y|| << 1 unamplified (~identity) while bounding
    large retrieval activations ||y|| >> 1 to unit RMS.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        x_fp32 = x.float()
        ms = x_fp32.square().mean(-1, keepdim=True)
        out = x_fp32 * torch.rsqrt(1.0 + ms)
        return out.to(x.dtype) * self.weight


class MultiTapKeyContext(nn.Module):
    """Strictly causal 1-tap or 2-tap predecessor context projection into Q and K.

    taps=1 matches LowRankKeyContext parameter-for-parameter (`prev_u` [B,1,d]).
    taps=2 projects both u_{t-1} and u_{t-2} through rank-r bottlenecks (`prev_u` [B,2,d]).
    """

    def __init__(self, dim: int, q_dim: int, k_dim: Optional[int], rank: int, taps: int = 1) -> None:
        super().__init__()
        if taps not in (1, 2):
            raise ValueError("taps must be 1 or 2")
        self.dim = dim
        self.rank = rank
        self.taps = taps
        self.down = nn.Linear(dim, rank, bias=False)
        self.down_tap2 = nn.Linear(dim, rank, bias=False) if taps == 2 else None
        self.to_q = nn.Linear(rank, q_dim, bias=False)
        self.to_k = nn.Linear(rank, k_dim, bias=False) if k_dim is not None else None

    def forward(
        self, u: Tensor, prev_u: Optional[Tensor] = None
    ) -> Tuple[Tensor, Optional[Tensor], Tensor]:
        b, t, d = u.shape
        if t == 0:
            dq = u.new_zeros(b, 0, self.to_q.out_features)
            dk = u.new_zeros(b, 0, self.to_k.out_features) if self.to_k is not None else None
            keep = prev_u if prev_u is not None else u.new_zeros(b, self.taps, d)
            return dq, dk, keep

        if self.taps == 1:
            head = u.new_zeros(b, 1, d) if prev_u is None else prev_u[:, -1:, :]
            u_prev1 = torch.cat((head, u[:, :-1, :]), dim=1)
            c = self.down(u_prev1)
            next_prev = u[:, -1:, :]
        else:
            head2 = u.new_zeros(b, 2, d) if prev_u is None else prev_u
            u_ext = torch.cat((head2, u), dim=1)  # [B, t+2, d]
            u_prev1 = u_ext[:, 1 : 1 + t, :]
            u_prev2 = u_ext[:, 0:t, :]
            c = self.down(u_prev1) + self.down_tap2(u_prev2)
            next_prev = u_ext[:, -2:, :]

        dq = self.to_q(c)
        dk = self.to_k(c) if self.to_k is not None else None
        return dq, dk, next_prev
