"""Mamba-2 CPU reference implementation.

FAITHFUL CPU PORT -- NOT the optimized GPU implementation.

This is a mathematical CPU reference for Mamba-2, traced to the official
upstream source and the original Mamba-2 formulation. It is deliberately
separate from `mamba_ssm.modules.mamba2_simple.Mamba2Simple`, which cannot
import in this CPU-only Windows environment because its package
initialization imports Triton.

Primary references:
  - https://github.com/state-spaces/mamba
  - https://arxiv.org/abs/2405.21060
  - upstream/mamba/mamba_ssm/modules/mamba2_simple.py  (architecture)
  - upstream/mamba/mamba_ssm/modules/ssd_minimal.py    (SSD reference, Listing 1)

Upstream commit: e9594ce1c732d97440f0332fdc43170a2294dbfa (Apache-2.0)

The following official mechanisms are preserved:
  * Input projection to [z, x, B, C, dt]
  * Depthwise causal 1D convolution over [x, B, C]
  * Softplus time steps (dt)
  * Negative exponential A parameterization (A = -exp(A_log))
  * SSD (state-space duality) scan via the Listing-1 parallel formulation
  * D "skip" connection
  * Gated RMS normalization (norm_before_gate=False: RMSNorm(x * silu(z)))
  * Output projection

This module is PURE PYTORCH and runs on CPU. It does NOT use Triton,
causal_conv1d, or the fused mamba_chunk_scan_combined kernel. The SSD
computation is a direct port of `ssd_minimal_discrete` from
`ssd_minimal.py` (pure PyTorch, no Triton).

Every result produced by this class must be labeled as coming from a
CPU reference implementation, never as optimized Mamba-2 GPU performance.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from einops import rearrange, repeat


# ---------------------------------------------------------------------------
# SSD primitives ported from upstream/mamba/mamba_ssm/modules/ssd_minimal.py
# (Listing 1 of the Mamba-2 paper). Pure PyTorch; no Triton dependency.
# ---------------------------------------------------------------------------

def segsum(x: Tensor) -> Tensor:
    """More stable segment sum calculation (ported from ssd_minimal.py).

    For a 1-D sequence x of length T, returns a [T, T] matrix where entry
    (i, j) = sum(x[j:i+1]) if j <= i else -inf. Used to build the causal
    decay matrix exp(segsum(A)) for intra-chunk outputs.
    """
    T = x.size(-1)
    x = repeat(x, "... d -> ... d e", e=T)  # matches ssd_minimal.py exactly
    mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=-1)
    x = x.masked_fill(~mask, 0.0)
    x_segsum = torch.cumsum(x, dim=-2)
    mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=0)
    x_segsum = x_segsum.masked_fill(~mask, float("-inf"))
    return x_segsum


def ssd_minimal_discrete(
    X: Tensor,
    A: Tensor,
    B: Tensor,
    C: Tensor,
    block_len: int,
    initial_states: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """Discrete SSD scan, ported from `ssd_minimal_discrete` in ssd_minimal.py.

    This is Listing 1 from the Mamba-2 paper ("Minimal implementation of SSD").

    Arguments:
        X: (batch, length, n_heads, d_head)
        A: (batch, length, n_heads)        -- time-varying log-decays (already A*dt)
        B: (batch, length, n_heads, d_state)
        C: (batch, length, n_heads, d_state)
        block_len: chunk length (length must be divisible by block_len;
                 this reference pads at the end to satisfy this).
        initial_states: (batch, n_heads, d_head, d_state) or None.

    Returns:
        Y: (batch, length, n_heads, d_head)
        final_state: (batch, n_heads, d_head, d_state)

    Mathematical form (per head h, per head-dim p, per state n):
        S_t = A_t * S_{t-1} + B_t * x_t          (state recurrence, discrete)
        y_t = C_t * S_t                          (output)
    where the decay over a segment is the product of A's (implemented via
    exp of cumulative sums in log-space for stability).
    """
    assert X.dtype == A.dtype == B.dtype == C.dtype, "X, A, B, C must share dtype"
    batch, length, n_heads, d_head = X.shape
    d_state = B.shape[-1]
    assert length % block_len == 0, "length must be divisible by block_len"

    # Rearrange into blocks/chunks: [b, c, l, ...]
    X_c, A_c, B_c, C_c = [
        rearrange(x, "b (c l) ... -> b c l ...", l=block_len) for x in (X, A, B, C)
    ]

    # A_cumsum over time within each chunk: [b, h, c, l]
    A_c = rearrange(A_c, "b c l h -> b h c l")
    A_cumsum = torch.cumsum(A_c, dim=-1)

    # 1. Intra-chunk output (diagonal blocks): Y_diag[b, c, l, h, p]
    #    L[b, h, i, j] = exp(sum A over segment (j..i])  (causal)
    L = torch.exp(segsum(A_c))  # [b, h, c, l] -> broadcastable; segsum on last dim
    # segsum operates on the last dim; A_c is [b, h, c, l], segsum over l:
    L = torch.exp(segsum(A_c))  # [b, h, c, l] where L[..., i, j] = sum A_c[..., j:i+1]
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C_c, B_c, L, X_c)

    # 2. State accumulated within each chunk: states[b, c, h, p, n]
    decay_states = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum)  # [b, h, c, l]
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B_c, decay_states, X_c)

    # 3. Inter-chunk SSM recurrence: propagate state across chunks
    if initial_states is None:
        initial_states = torch.zeros_like(states[:, :1])  # [b, 1, h, p, n]
    states = torch.cat([initial_states, states], dim=1)  # [b, c+1, h, p, n]

    # decay_chunk[b, h, z, c] = exp(sum of last-A of each chunk over segment)
    last_A = A_cumsum[:, :, :, -1]  # [b, h, c]
    last_A_pad = F.pad(last_A, (1, 0))  # prepend 0 -> [b, h, c+1]
    decay_chunk = torch.exp(segsum(last_A_pad))  # [b, h, c+1, c+1]
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)  # [b, h, c+1, p, n]
    # NOTE: einsum "bhzc,bchpn->bzhpn" treats c (in bchpn) as the state index z
    #       and sums over the chunk axis of states. This matches the official
    #       formulation: new state at chunk z = sum over prior chunks c of
    #       decay(z->c) * state_at_chunk(c).
    states = new_states[:, :-1]  # [b, c, h, p, n]  (state at start of each chunk)
    final_state = new_states[:, -1]  # [b, h, p, n]

    # 4. State -> output conversion per chunk (off-diagonal blocks)
    state_decay_out = torch.exp(A_cumsum)  # [b, h, c, l]
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C_c, states, state_decay_out)

    Y = rearrange(Y_diag + Y_off, "b c l h p -> b (c l) h p")
    return Y, final_state


# ---------------------------------------------------------------------------
# Gated RMS normalization (CPU port of RMSNorm in layernorm_gated.py,
# is_rms_norm=True, norm_before_gate=False).
#
# Official semantics (from rms_norm_ref / LayerNorm docstring):
#   "If z is not None, we do norm(x * silu(z)) if norm_before_gate=False."
# silu(z) = z * sigmoid(z). Computed in FP32 for stability, cast back.
# ---------------------------------------------------------------------------

def gated_rms_norm(x: Tensor, z: Tensor, weight: Tensor, eps: float = 1e-5) -> Tensor:
    dtype = x.dtype
    x_f = x.float()
    z_f = z.float()
    w_f = weight.float()
    # norm_before_gate=False: gate applied BEFORE normalization
    x_f = x_f * F.silu(z_f)
    rstd = 1.0 / torch.sqrt((x_f.square()).mean(dim=-1, keepdim=True) + eps)
    out = x_f * rstd * w_f
    return out.to(dtype)


# ---------------------------------------------------------------------------
# Mamba-2 CPU reference module
# ---------------------------------------------------------------------------

class Mamba2CPUReference(nn.Module):
    """CPU reference for Mamba2Simple (official Mamba-2 mixer block).

    Mirrors `mamba_ssm.modules.mamba2_simple.Mamba2Simple` but replaces the
    Triton-fused SSD and gated norm with pure-PyTorch CPU equivalents.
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
        chunk_size: int = 256,
        bias: bool = False,
        conv_bias: bool = True,
        learnable_init_states: bool = False,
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
        self.chunk_size = chunk_size
        self.learnable_init_states = learnable_init_states

        # Order: [z, x, B, C, dt]
        d_in_proj = 2 * self.d_inner + 2 * self.ngroups * self.d_state + self.nheads
        self.in_proj = nn.Linear(self.d_model, d_in_proj, bias=bias, **factory_kwargs)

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

        # Learnable initial states (optional)
        if self.learnable_init_states:
            self.init_states = nn.Parameter(
                torch.zeros(self.nheads, self.headdim, self.d_state, **factory_kwargs)
            )
        else:
            self.register_parameter("init_states", None)

        # dt bias: initialize in log-space then invert softplus
        dt = torch.exp(
            torch.rand(self.nheads, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        dt = torch.clamp(dt, min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))  # inverse of softplus
        self.dt_bias = nn.Parameter(inv_dt)

        # A parameter: negative exponential parameterization, A = -exp(A_log)
        assert A_init_range[0] > 0 and A_init_range[1] >= A_init_range[0]
        # factory_kwargs may carry dtype=None; A_log is created in float32 then cast.
        a_kwargs = {k: v for k, v in factory_kwargs.items() if k != "dtype"}
        A = torch.empty(self.nheads, dtype=torch.float32, **a_kwargs).uniform_(*A_init_range)
        A_log = torch.log(A).to(dtype=dtype if dtype is not None else torch.float32)
        self.A_log = nn.Parameter(A_log)
        self.A_log._no_weight_decay = True

        # D skip parameter
        self.D = nn.Parameter(torch.ones(self.nheads, **factory_kwargs))
        self.D._no_weight_decay = True

        # Gated RMS norm (norm_before_gate=False)
        self.norm_weight = nn.Parameter(torch.ones(self.d_inner, **factory_kwargs))
        self.norm_eps = 1e-5

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)

    def _ssd(
        self,
        x_h: Tensor,   # [B, L, H, P]
        dt: Tensor,    # [B, L, H]
        B_h: Tensor,   # [B, L, H, N]  (expanded from ngroups to nheads)
        C_h: Tensor,   # [B, L, H, N]
    ) -> Tensor:
        batch, length, n_heads, d_head = x_h.shape
        block_len = self.chunk_size

        # Pad length to a multiple of block_len (end-padding is safe: SSD is
        # causal, so real-position outputs are unaffected; we crop them back).
        pad = (block_len - length % block_len) % block_len
        if pad:
            pad_shape = (0, 0, 0, 0, 0, pad)  # pad the length (dim 1)
            x_h = F.pad(x_h, pad_shape)
            dt = F.pad(dt, (0, 0, 0, pad))
            B_h = F.pad(B_h, pad_shape)
            C_h = F.pad(C_h, pad_shape)
            length_pad = length + pad
        else:
            length_pad = length

        # Scale by dt, mirroring ssd_minimal test usage:
        #   ssd_minimal_discrete(x * dt[..., None], A * dt, B, C, chunk_size)
        dt_exp = dt.unsqueeze(-1)  # [B, L, H, 1]
        X_ssd = x_h * dt_exp  # [B, L, H, P]
        A_base = -torch.exp(self.A_log)  # [H]
        A_time = A_base[None, None, :] * dt  # [B, L, H]

        Y, _final_state = ssd_minimal_discrete(
            X_ssd, A_time, B_h, C_h, block_len=block_len, initial_states=None
        )
        Y = Y[:, :length]  # crop padding

        # D skip connection: Y += D * x
        Y = Y + self.D.view(1, 1, n_heads, 1) * x_h[:, :length]
        return Y

    def forward(self, u: Tensor) -> Tensor:
        """Forward pass.

        Arguments:
            u: (B, L, d_model)

        Returns:
            out: (B, L, d_model)
        """
        batch, seqlen, dim = u.shape
        d_inner = self.d_inner
        n_heads = self.nheads
        headdim = self.headdim
        ngroups = self.ngroups
        d_state = self.d_state

        # Input projection -> [z, x, B, C, dt]
        zxbcdt = self.in_proj(u)  # [B, L, d_in_proj]
        z, xBC, dt = torch.split(
            zxbcdt,
            [d_inner, d_inner + 2 * ngroups * d_state, n_heads],
            dim=-1,
        )
        dt = F.softplus(dt + self.dt_bias)  # [B, L, n_heads]

        # Depthwise causal 1D convolution over [x, B, C]
        xBC = self.act(self.conv1d(xBC.transpose(1, 2)).transpose(1, 2))
        xBC = xBC[:, :seqlen, :]  # crop to original length (causal; see module note)

        # Split into x (value), B, C
        x, B, C = torch.split(
            xBC,
            [d_inner, ngroups * d_state, ngroups * d_state],
            dim=-1,
        )

        # Reshape for SSD (multi-head)
        x_h = x.view(batch, seqlen, n_heads, headdim)  # [B, L, H, P]

        # Expand B, C from ngroups to nheads (each group's state shared by its heads)
        heads_per_group = n_heads // ngroups
        B_h = B.view(batch, seqlen, ngroups, d_state).repeat_interleave(
            heads_per_group, dim=2
        )  # [B, L, H, N]
        C_h = C.view(batch, seqlen, ngroups, d_state).repeat_interleave(
            heads_per_group, dim=2
        )  # [B, L, H, N]

        # SSD scan
        y_h = self._ssd(x_h, dt, B_h, C_h)  # [B, L, H, P]
        y = y_h.reshape(batch, seqlen, d_inner)

        # Gated RMS normalization: norm_before_gate=False -> RMSNorm(y * silu(z))
        y = gated_rms_norm(y, z, self.norm_weight, eps=self.norm_eps)

        # Output projection
        out = self.out_proj(y)
        return out

    def parameter_count(self) -> dict:
        total = trainable = non_trainable = 0
        per_part: dict[str, int] = {}
        for name, p in self.named_parameters():
            n = p.numel()
            total += n
            if p.requires_grad:
                trainable += n
            else:
                non_trainable += n
            top = name.split(".")[0]
            per_part[top] = per_part.get(top, 0) + n
        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
            "non_trainable_parameters": non_trainable,
            "parameters_per_top_level_module": per_part,
        }


__all__ = [
    "Mamba2CPUReference",
    "segsum",
    "ssd_minimal_discrete",
    "gated_rms_norm",
]
