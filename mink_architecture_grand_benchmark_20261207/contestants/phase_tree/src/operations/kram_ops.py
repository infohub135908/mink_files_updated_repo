"""Core mathematical operations for MINK-PRAXIS (PRISM-2).

Provides:
  - RMSNorm, apply_rope (with arbitrary position offsets for chunked/decode), SwiGLU
  - LowRankKeyContext: strictly causal 1-step predecessor key/query conditioning
  - sequential_kram: step-by-step reference Key-Residual Associative Memory
  - chunk_kram: exact chunkwise-parallel WY formulation matching sequential_kram
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with FP32 variance reduction."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.square().mean(-1, keepdim=True) + self.eps)
        return (normed.to(x.dtype)) * self.weight


def apply_rope(x: Tensor, positions: Tensor, theta: float = 10000.0) -> Tensor:
    """Apply Rotary Position Embeddings to x:[B, T, H, D] with even head_dim D."""
    d = x.shape[-1]
    if d % 2 != 0:
        raise ValueError("RoPE requires an even head dimension")
    inv = 1.0 / (theta ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d))
    angles = positions.float().unsqueeze(-1) * inv
    cos = angles.cos().to(x.dtype)[None, :, None, :]
    sin = angles.sin().to(x.dtype)[None, :, None, :]
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network without bias."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class LowRankKeyContext(nn.Module):
    """Strictly causal 1-step predecessor context projection into Q and K.

    Reads u_{t-1} (zero-padded at t=0; or prev_tail if streaming across chunks)
    and projects through a rank-r bottleneck into Q and optionally K.
    """

    def __init__(self, dim: int, q_dim: int, k_dim: Optional[int], rank: int) -> None:
        super().__init__()
        self.dim = dim
        self.rank = rank
        self.down = nn.Linear(dim, rank, bias=False)
        self.to_q = nn.Linear(rank, q_dim, bias=False)
        self.to_k = nn.Linear(rank, k_dim, bias=False) if k_dim is not None else None

    def forward(
        self, u: Tensor, prev_u: Optional[Tensor] = None
    ) -> Tuple[Tensor, Optional[Tensor], Tensor]:
        """Return (dq, dk, last_u_for_next_chunk)."""
        b, t, d = u.shape
        if t == 0:
            dq = u.new_zeros(b, 0, self.to_q.out_features)
            dk = u.new_zeros(b, 0, self.to_k.out_features) if self.to_k is not None else None
            return dq, dk, (prev_u if prev_u is not None else u.new_zeros(b, 1, d))
        if prev_u is None:
            head = u.new_zeros(b, 1, d)
        else:
            head = prev_u
        u_prev = torch.cat((head, u[:, :-1, :]), dim=1)
        c = self.down(u_prev)
        dq = self.to_q(c)
        dk = self.to_k(c) if self.to_k is not None else None
        next_prev = u[:, -1:, :]
        return dq, dk, next_prev


def sequential_kram(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor,
    beta: Tensor,
    initial_state: Optional[Tensor] = None,
    use_delta_rule: bool = True,
) -> Tuple[Tensor, Tensor]:
    """Reference step-by-step Key-Residual Associative Memory recurrence.

    Shapes:
      q, k, v: [B, T, H, D]
      alpha, beta: [B, T, H]
      initial_state: [B, H, D, D] or None
    """
    b, t, h, dh = q.shape
    state = q.new_zeros(b, h, dh, dh) if initial_state is None else initial_state.clone()
    outs = []
    for i in range(t):
        ai = alpha[:, i, :, None, None]
        bi = beta[:, i, :, None, None]
        ki, vi, qi = k[:, i], v[:, i], q[:, i]
        s_dec = ai * state
        if use_delta_rule:
            pred_v = torch.einsum("bhd,bhde->bhe", ki, s_dec)
            err = vi - pred_v
        else:
            err = vi
        state = s_dec + bi * torch.einsum("bhd,bhe->bhde", ki, err)
        outs.append(torch.einsum("bhd,bhde->bhe", qi, state))
    out = torch.stack(outs, dim=1) if outs else q.new_zeros(b, 0, h, dh)
    return out, state


def chunk_kram(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor,
    beta: Tensor,
    chunk_size: int = 16,
    initial_state: Optional[Tensor] = None,
    use_delta_rule: bool = True,
) -> Tuple[Tensor, Tensor]:
    """Exact chunkwise-parallel WY Key-Residual Associative Memory.

    Mathematically identical to sequential_kram (with decay-before-delta order):
      S_t = alpha_t * S_{t-1} + beta_t * k_t * (v_t - (alpha_t * S_{t-1})^T k_t)^T
    Log-decays are accumulated in FP32 for numerical stability.
    """
    b, t, h, dh = q.shape
    if t == 0:
        state = q.new_zeros(b, h, dh, dh) if initial_state is None else initial_state
        return q.new_zeros(b, 0, h, dh), state

    if not use_delta_rule:
        # Pure linear retention without delta error subtraction (used in Phase VIII ablation)
        return sequential_kram(q, k, v, alpha, beta, initial_state=initial_state, use_delta_rule=False)

    c = min(chunk_size, max(t, 1))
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
    alpha_c = alpha.permute(0, 2, 1).reshape(b, h, n_chunks, c).float().clamp(min=1e-6)
    beta_c = beta.permute(0, 2, 1).reshape(b, h, n_chunks, c)

    # Accumulate log-decays in FP32 to prevent BF16 drift
    g = torch.cumsum(torch.log(alpha_c), dim=-1)  # [B, H, N, C]
    g_exp = torch.exp(g).to(q.dtype)
    diff = g.unsqueeze(-1) - g.unsqueeze(-2)
    tril_mask = torch.tril(torch.ones(c, c, device=q.device, dtype=torch.bool))
    strict_tril = torch.tril(torch.ones(c, c, device=q.device, dtype=torch.bool), diagonal=-1)
    decay_mat = torch.exp(diff.masked_fill(~tril_mask, float("-inf"))).to(q.dtype)
    decay_strict = decay_mat.masked_fill(~strict_tril, 0.0)

    kb = k_c * beta_c.unsqueeze(-1)
    a_mat = torch.matmul(kb, k_c.transpose(-1, -2)) * decay_strict
    eye = torch.eye(c, device=q.device, dtype=torch.float32)
    l_sys = eye + a_mat.float()

    rhs_u = (v_c * beta_c.unsqueeze(-1)).float()
    rhs_w = (kb * g_exp.unsqueeze(-1)).float()
    u_mat = torch.linalg.solve_triangular(l_sys, rhs_u, upper=False, unitriangular=True).to(q.dtype)
    w_mat = torch.linalg.solve_triangular(l_sys, rhs_w, upper=False, unitriangular=True).to(q.dtype)
    qk_mat = torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_mat

    g_end = g[:, :, :, -1:]
    decay_to_end = torch.exp(g_end - g).to(q.dtype)
    chunk_decay = torch.exp(g_end.squeeze(-1)).to(q.dtype)

    state = q.new_zeros(b, h, dh, dh) if initial_state is None else initial_state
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
