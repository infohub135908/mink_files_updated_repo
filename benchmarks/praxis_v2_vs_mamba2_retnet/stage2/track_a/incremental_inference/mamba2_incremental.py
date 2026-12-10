"""Mamba-2 incremental-state (autoregressive decoding) CPU reference.

FAITHFUL CPU PORT -- NOT the optimized GPU implementation.

This module implements a single-token / multi-token incremental inference API
for Mamba-2, traced to the official upstream implementation:

  - upstream/mamba/mamba_ssm/modules/mamba2.py  (Mamba2: step(), allocate_inference_cache(), _get_states_from_cache())
  - upstream/mamba/mamba_ssm/modules/ssd_minimal.py  (SSD Listing 1)
  - upstream/mamba/mamba_ssm/ops/triton/selective_state_update.py  (selective_state_update_ref: exact S_t equations)
  - upstream/mamba/mamba_ssm/utils/generation.py  (InferenceParams, decode loop pattern)

Upstream commit: e9594ce1c732d97440f0332fdc43170a2294dbfa (Apache-2.0)

The official Mamba2Simple block does NOT expose an incremental API
(forward(u, seq_idx=None) is full-sequence only). The full Mamba2 block does:
step(hidden_states, conv_state, ssm_state) and allocate_inference_cache().
This module rebuilds that incremental path in pure PyTorch for CPU, using the
exact equations from selective_state_update_ref and Mamba2.step().

State components (per layer, per batch entry):
  conv_state : [B, conv_dim, d_conv]   -- causal conv1d delay line
             conv_dim = d_inner + 2 * ngroups * d_state
  ssm_state  : [B, nheads, headdim, d_state]  -- SSM recurrent state S_t

State update (per token), from selective_state_update_ref (lines 224-285) and
Mamba2.step() (mamba2.py lines 278-343):

  1. Project:  zxbcdt = in_proj(hidden)                      -> [B, d_in_proj]
  2. Split:    z, xBC, dt                                   (xBC includes conv branch)
  3. Conv step (delay line):
        conv_state = roll(conv_state, -1, dim=-1);  conv_state[:, :, -1] = xBC
        xBC = sum(conv_state * conv_weight, dim=-1) + conv_bias   -> [B, conv_dim]
        xBC = silu(xBC)
  4. Split xBC -> x [B, d_ssm], B [B, ngroups*d_state], C [B, ngroups*d_state]
  5. Discretize:
        A = -exp(A_log)                                        -> [nheads]
        dt = softplus(dt + dt_bias)                            -> [B, nheads]
        dA = exp(dt * A)                                       -> [B, nheads]   (per-step decay/leak)
  6. SSM step:
        x_h = x.view(B, nheads, headdim)
        B_h, C_h expanded from ngroups to nheads
        dBx = einsum("bh,bn,bhp->bhpn", dt, B_h, x_h)          -> [B, H, P, N]
        ssm_state = dA[:, :, None, None] * ssm_state + dBx     -> S_t = dA*S_{t-1} + dB*x_t
        y = einsum("bhpn,bn->bhp", ssm_state, C_h)             -> [B, H, P]
        y = y + D[:, None] * x_h                               -> skip connection
  7. Gate/norm:  y = RMSNorm(y) * silu(z)   (norm_before_gate=False semantics:
        RMSNorm(y * silu(z))  -- here applied as norm(y) * silu(z) to match the
        Stage 1 gated_rms_norm convention used in Mamba2CPUReference)
  8. Output:   out = out_proj(y)                              -> [B, d_model]

Usage:
    m = Mamba2Incremental(d_model=16, d_state=8, d_conv=4, expand=2, headdim=8, ngroups=1, chunk_size=4)
    conv_state, ssm_state = m.allocate_inference_cache(batch_size=2)
    out_full = m(u_full)                                          # reference full-sequence
    outs = []
    states = m.allocate_inference_cache(2)
    for t in range(seq_len):
        out_t, states = m.step(u[:, t:t+1, :], *states)
        outs.append(out_t)
    out_inc = torch.cat(outs, dim=1)
    assert allclose(out_inc, out_full, tol)   # equivalence gate

Never claim decoding speed without passing the equivalence tests in
test_equivalence.py.
"""

from __future__ import annotations

import math
import sys
from typing import Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from einops import rearrange

# Stage 1 Mamba-2 CPU reference (for full-sequence equivalence comparison).
_STAGE1_ADAPTERS = r"D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet\adapters"
if _STAGE1_ADAPTERS not in sys.path:
    sys.path.insert(0, _STAGE1_ADAPTERS)


def _rms_norm(x: Tensor, weight: Tensor, eps: float = 1e-5) -> Tensor:
    """RMSNorm in FP32, cast back to input dtype (matches Stage 1 convention)."""
    dtype = x.dtype
    x_f = x.float()
    w_f = weight.float()
    rstd = 1.0 / torch.sqrt((x_f.square()).mean(dim=-1, keepdim=True) + eps)
    return (x_f * rstd * w_f).to(dtype)


class Mamba2Incremental(nn.Module):
    """Incremental-state Mamba-2 CPU reference for autoregressive decoding.

    Mirrors the official Mamba2.step() / allocate_inference_cache() path but in
    pure PyTorch, traceable to selective_state_update_ref and ssd_minimal.py.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 128,
        ngroups: int = 1,
        A_init_range: tuple = (1, 16),
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init_floor: float = 1e-4,
        bias: bool = False,
        conv_bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = expand * d_model
        self.headdim = headdim
        self.ngroups = ngroups
        assert self.d_inner % self.headdim == 0, "d_inner must be divisible by headdim"
        self.nheads = self.d_inner // self.headdim
        assert self.nheads % self.ngroups == 0, "nheads must be divisible by ngroups"
        self.heads_per_group = self.nheads // self.ngroups

        # --- Input projection: [z, x, B, C, dt] ---
        d_in_proj = 2 * self.d_inner + 2 * self.ngroups * self.d_state + self.nheads
        self.in_proj = nn.Linear(self.d_model, d_in_proj, bias=bias, **factory_kwargs)

        # --- Depthwise causal conv1d ---
        conv_dim = self.d_inner + 2 * self.ngroups * self.d_state
        self.conv1d = nn.Conv1d(
            in_channels=conv_dim,
            out_channels=conv_dim,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=conv_dim,
            padding=d_conv - 1,
            **factory_kwargs,
        )
        self.act = nn.SiLU()

        # --- dt bias (inverse-softplus init) ---
        dt = torch.exp(
            torch.rand(self.nheads, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        dt = torch.clamp(dt, min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)

        # --- A parameter: negative exponential ---
        assert A_init_range[0] > 0 and A_init_range[1] >= A_init_range[0]
        a_kwargs = {k: v for k, v in factory_kwargs.items() if k != "dtype"}
        A = torch.empty(self.nheads, dtype=torch.float32, **a_kwargs).uniform_(*A_init_range)
        self.A_log = nn.Parameter(torch.log(A).to(dtype=dtype if dtype is not None else torch.float32))
        self.A_log._no_weight_decay = True

        # --- D skip parameter ---
        self.D = nn.Parameter(torch.ones(self.nheads, **factory_kwargs))
        self.D._no_weight_decay = True

        # --- Gated RMS norm ---
        self.norm_weight = nn.Parameter(torch.ones(self.d_inner, **factory_kwargs))
        self.norm_eps = 1e-5

        # --- Output projection ---
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------
    def allocate_inference_cache(
        self, batch_size: int, device=None, dtype=None
    ) -> Tuple[Tensor, Tensor]:
        """Allocate zero conv_state and ssm_state for a batch.

        Returns (conv_state, ssm_state):
          conv_state: [B, conv_dim, d_conv]   (transposed layout, matching Mamba2)
          ssm_state:  [B, nheads, headdim, d_state]
        """
        dev = device if device is not None else self.in_proj.weight.device
        dt = dtype if dtype is not None else self.in_proj.weight.dtype
        conv_dim = self.d_inner + 2 * self.ngroups * self.d_state
        conv_state = torch.zeros(batch_size, conv_dim, self.d_conv, device=dev, dtype=dt)
        ssm_state = torch.zeros(
            batch_size, self.nheads, self.headdim, self.d_state, device=dev, dtype=dt
        )
        return conv_state, ssm_state

    def reset_states(self, conv_state: Tensor, ssm_state: Tensor) -> None:
        """In-place reset of state tensors to zero."""
        conv_state.zero_()
        ssm_state.zero_()

    # ------------------------------------------------------------------
    # Single-token step
    # ------------------------------------------------------------------
    def step(
        self,
        hidden_states: Tensor,
        conv_state: Tensor,
        ssm_state: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Process exactly one token (hidden_states: [B, 1, d_model]).

        Mirrors Mamba2.step() (mamba2.py lines 278-343) and
        selective_state_update_ref (selective_state_update.py lines 224-285).

        Returns (out, conv_state, ssm_state) with states updated in place.
        """
        assert hidden_states.shape[1] == 1, "step() expects exactly one token (seq len 1)"
        batch = hidden_states.shape[0]
        d_inner = self.d_inner
        n_heads = self.nheads
        headdim = self.headdim
        ngroups = self.ngroups
        d_state = self.d_state

        # 1. Project: zxbcdt = in_proj(hidden.squeeze(1))  -> [B, d_in_proj]
        zxbcdt = self.in_proj(hidden_states.squeeze(1))

        # 2. Split into z, xBC, dt   (no MLP branch: d_ssm == d_inner here)
        z, xBC, dt = torch.split(
            zxbcdt,
            [d_inner, d_inner + 2 * ngroups * d_state, n_heads],
            dim=-1,
        )
        dt = F.softplus(dt + self.dt_bias)  # [B, nheads]

        # 3. Conv step: delay-line update
        #    conv_state: [B, conv_dim, d_conv]
        conv_state.copy_(torch.roll(conv_state, shifts=-1, dims=-1))
        conv_state[:, :, -1] = xBC  # write new input at last tap
        # conv_weight: [conv_dim, 1, d_conv] -> view [conv_dim, d_conv]
        conv_weight = self.conv1d.weight.view(self.d_inner + 2 * ngroups * d_state, self.d_conv)
        xBC = torch.sum(conv_state * conv_weight, dim=-1)  # [B, conv_dim]
        if self.conv1d.bias is not None:
            xBC = xBC + self.conv1d.bias
        xBC = self.act(xBC)  # silu

        # 4. Split xBC -> x, B, C
        x, B, C = torch.split(
            xBC,
            [d_inner, ngroups * d_state, ngroups * d_state],
            dim=-1,
        )

        # 5. Reshape for multi-head SSM
        x_h = x.view(batch, n_heads, headdim)  # [B, H, P]
        heads_per_group = self.heads_per_group
        B_h = B.view(batch, ngroups, d_state).repeat_interleave(heads_per_group, dim=1)  # [B, H, N]
        C_h = C.view(batch, ngroups, d_state).repeat_interleave(heads_per_group, dim=1)  # [B, H, N]

        # 6. Discretize
        A = -torch.exp(self.A_log.float())  # [H], always negative
        dA = torch.exp(dt * A)  # [B, H]  per-step decay/leak: exp(dt * A)

        # 7. SSM step: S_t = dA * S_{t-1} + dB * x_t
        #    dBx = einsum("bh,bn,bhp->bhpn", dt, B_h, x_h)
        dBx = torch.einsum("bh,bhn,bhp->bhpn", dt, B_h, x_h)  # [B, H, P, N]
        ssm_state.copy_(dA[:, :, None, None] * ssm_state + dBx)  # S_t = dA*S_{t-1} + dBx

        # 8. Output: y = C @ S_t + D * x
        y = torch.einsum("bhpn,bhn->bhp", ssm_state.to(dtype=torch.float32), C_h)  # [B, H, P]
        y = y + self.D.view(1, n_heads, 1) * x_h  # skip connection
        y = rearrange(y, "b h p -> b (h p)")  # [B, d_inner]

        # 9. Gate / norm: RMSNorm(y * silu(z))   (norm_before_gate=False convention,
        #    matches Stage 1 gated_rms_norm: x * silu(z) then RMSNorm in FP32)
        y = _rms_norm(y * F.silu(z), self.norm_weight, eps=self.norm_eps)

        # 10. Output projection
        out = self.out_proj(y)  # [B, d_model]
        return out.unsqueeze(1), conv_state, ssm_state  # [B, 1, d_model]

    # ------------------------------------------------------------------
    # Full-sequence reference (single pass, for equivalence testing)
    # ------------------------------------------------------------------
    def forward_full(self, u: Tensor) -> Tensor:
        """Full-sequence forward pass using the same parameters.

        This reuses the Mamba2CPUReference computation path so the incremental
        `step()` can be compared against a single full-sequence pass.
        """
        from mamba2_cpu_reference import Mamba2CPUReference  # noqa: E402
        ref = Mamba2CPUReference(
            d_model=self.d_model,
            d_state=self.d_state,
            d_conv=self.d_conv,
            expand=self.expand,
            headdim=self.headdim,
            ngroups=self.ngroups,
            chunk_size=4,
            bias=False,
            conv_bias=True,
        )
        # Copy parameters so the comparison is apples-to-apples
        ref.load_state_dict(self.state_dict())
        return ref(u)

    # ------------------------------------------------------------------
    # Multi-token continuation
    # ------------------------------------------------------------------
    def forward_incremental(self, u: Tensor, conv_state: Tensor, ssm_state: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Process a full sequence token-by-token via step().

        Returns ([B, L, d_model] output, final conv_state, final ssm_state),
        leaving conv_state/ssm_state at the final position (suitable for
        continuation).
        """
        batch, seqlen, _ = u.shape
        outs = []
        for t in range(seqlen):
            out_t, conv_state, ssm_state = self.step(u[:, t : t + 1, :], conv_state, ssm_state)
            outs.append(out_t)
        return torch.cat(outs, dim=1), conv_state, ssm_state

    def parameter_report(self) -> dict:
        total = trainable = non_trainable = 0
        for name, p in self.named_parameters():
            n = p.numel()
            total += n
            if p.requires_grad:
                trainable += n
            else:
                non_trainable += n
        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
            "non_trainable_parameters": non_trainable,
        }

__all__ = [
    "Mamba2Incremental",
    "_rms_norm",
]
