"""Phase X Generalized KRAM Reference & Fast Vectorized WY Operations.

Supports:
  1. Exact coupled delta rule: beta_erase == beta_write == beta (100% compatible with V1/V2).
  2. Gated DeltaNet-2 decoupled erase/write control: separate beta_erase and beta_write
     using exact lower-unitriangular WY chunkwise equivalence.
  3. Zero-reallocation mask/eye cache + fast single-chunk and unbind multi-chunk paths.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import Tensor
import torch.nn.functional as F

_MASK_CACHE: Dict[Tuple[int, str], Tuple[Tensor, Tensor, Tensor]] = {}


def _get_chunk_buffers(c: int, device: torch.device) -> Tuple[Tensor, Tensor, Tensor]:
    key = (c, str(device))
    buf = _MASK_CACHE.get(key)
    if buf is None:
        ones = torch.ones(c, c, device=device, dtype=torch.bool)
        tril_mask = torch.tril(ones)
        strict_tril = torch.tril(ones, diagonal=-1)
        eye = torch.eye(c, device=device, dtype=torch.float32)
        buf = (tril_mask, strict_tril, eye)
        _MASK_CACHE[key] = buf
    return buf


def sequential_kram_generalized(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor,
    beta_write: Tensor,
    beta_erase: Optional[Tensor] = None,
    initial_state: Optional[Tensor] = None,
    use_delta_rule: bool = True,
) -> Tuple[Tensor, Tensor]:
    """Exact step-by-step reference recurrence for coupled or decoupled KRAM."""
    if beta_erase is None:
        beta_erase = beta_write
    b, t, h, dh = q.shape
    state = q.new_zeros(b, h, dh, dh) if initial_state is None else initial_state.clone()
    if t == 0:
        return q.new_zeros(b, 0, h, dh), state

    outs = []
    for i in range(t):
        ai = alpha[:, i, :, None, None]
        bwi = beta_write[:, i, :, None, None]
        bei = beta_erase[:, i, :, None, None]
        ki, vi, qi = k[:, i], v[:, i], q[:, i]
        s_dec = ai * state
        if use_delta_rule:
            pred_v = torch.einsum("bhd,bhde->bhe", ki, s_dec)
            v_tilde = bwi.squeeze(-1) * vi - bei.squeeze(-1) * pred_v
        else:
            v_tilde = bwi.squeeze(-1) * vi
        state = s_dec + torch.einsum("bhd,bhe->bhde", ki, v_tilde)
        outs.append(torch.einsum("bhd,bhde->bhe", qi, state))
    return torch.stack(outs, dim=1), state


def chunk_kram_generalized(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor,
    beta_write: Tensor,
    beta_erase: Optional[Tensor] = None,
    chunk_size: int = 16,
    initial_state: Optional[Tensor] = None,
    use_delta_rule: bool = True,
) -> Tuple[Tensor, Tensor]:
    """Exact chunkwise-parallel WY formulation for coupled or decoupled erase/write KRAM."""
    if beta_erase is None:
        beta_erase = beta_write
    b, t, h, dh = q.shape
    if t == 0:
        state = q.new_zeros(b, h, dh, dh) if initial_state is None else initial_state
        return q.new_zeros(b, 0, h, dh), state

    if not use_delta_rule:
        return sequential_kram_generalized(
            q, k, v, alpha, beta_write, beta_erase=beta_erase, initial_state=initial_state, use_delta_rule=False
        )

    c = min(chunk_size, max(t, 1))
    pad = (c - t % c) % c
    if pad:
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        alpha = F.pad(alpha, (0, 0, 0, pad), value=1.0)
        beta_write = F.pad(beta_write, (0, 0, 0, pad), value=0.0)
        beta_erase = F.pad(beta_erase, (0, 0, 0, pad), value=0.0)

    t_pad = q.shape[1]
    n_chunks = t_pad // c

    q_c = q.permute(0, 2, 1, 3).reshape(b, h, n_chunks, c, dh)
    k_c = k.permute(0, 2, 1, 3).reshape(b, h, n_chunks, c, dh)
    v_c = v.permute(0, 2, 1, 3).reshape(b, h, n_chunks, c, dh)
    alpha_c = alpha.permute(0, 2, 1).reshape(b, h, n_chunks, c).float().clamp(min=1e-6)
    bw_c = beta_write.permute(0, 2, 1).reshape(b, h, n_chunks, c)
    be_c = beta_erase.permute(0, 2, 1).reshape(b, h, n_chunks, c)

    g = torch.cumsum(torch.log(alpha_c), dim=-1)  # [B, H, N, C]
    g_exp = torch.exp(g).to(q.dtype)
    g_end = g[:, :, :, -1:]
    decay_to_end = torch.exp(g_end - g).to(q.dtype)
    chunk_decay = torch.exp(g_end.squeeze(-1)).to(q.dtype)

    tril_mask, strict_tril, eye = _get_chunk_buffers(c, q.device)
    diff = g.unsqueeze(-1) - g.unsqueeze(-2)
    decay_mat = torch.exp(diff.masked_fill(~tril_mask, float("-inf"))).to(q.dtype)
    decay_strict = decay_mat.masked_fill(~strict_tril, 0.0)

    k_be = k_c * be_c.unsqueeze(-1)
    if c == 1:
        u_mat = (v_c * bw_c.unsqueeze(-1)).to(q.dtype)
        w_mat = (k_be * g_exp.unsqueeze(-1)).to(q.dtype)
    else:
        a_mat = torch.matmul(k_be, k_c.transpose(-1, -2)) * decay_strict
        l_sys = eye + a_mat.float()
        rhs_u = (v_c * bw_c.unsqueeze(-1)).float()
        rhs_w = (k_be * g_exp.unsqueeze(-1)).float()
        u_mat = torch.linalg.solve_triangular(l_sys, rhs_u, upper=False, unitriangular=True).to(q.dtype)
        w_mat = torch.linalg.solve_triangular(l_sys, rhs_w, upper=False, unitriangular=True).to(q.dtype)

    qk_mat = torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_mat
    qg_all = q_c * g_exp.unsqueeze(-1)
    k_end_all = k_c * decay_to_end.unsqueeze(-1)

    state = q.new_zeros(b, h, dh, dh) if initial_state is None else initial_state

    if n_chunks == 1:
        u0 = u_mat[:, :, 0]
        w0 = w_mat[:, :, 0]
        v_tilde = u0 - torch.matmul(w0, state)
        o_intra = torch.matmul(qk_mat[:, :, 0], v_tilde)
        o_inter = torch.matmul(qg_all[:, :, 0], state)
        out = (o_intra + o_inter).permute(0, 2, 1, 3)[:, :t]
        next_state = chunk_decay[:, :, 0, None, None] * state + torch.matmul(k_end_all[:, :, 0].transpose(-1, -2), v_tilde)
        return out, next_state

    u_chunks = u_mat.unbind(dim=2)
    w_chunks = w_mat.unbind(dim=2)
    qk_chunks = qk_mat.unbind(dim=2)
    qg_chunks = qg_all.unbind(dim=2)
    ke_chunks = k_end_all.unbind(dim=2)
    cd_chunks = chunk_decay.unbind(dim=2)

    outs = []
    for n in range(n_chunks):
        v_tilde = u_chunks[n] - torch.matmul(w_chunks[n], state)
        o_intra = torch.matmul(qk_chunks[n], v_tilde)
        o_inter = torch.matmul(qg_chunks[n], state)
        outs.append(o_intra + o_inter)
        state = cd_chunks[n][:, :, None, None] * state + torch.matmul(ke_chunks[n].transpose(-1, -2), v_tilde)

    out = torch.stack(outs, dim=2).reshape(b, h, t_pad, dh).permute(0, 2, 1, 3)[:, :t]
    return out, state
