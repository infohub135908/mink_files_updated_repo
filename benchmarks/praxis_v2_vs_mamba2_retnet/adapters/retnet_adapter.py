"""Benchmark adapter for the official Microsoft TorchScale RetNet retention core.

FAITHFUL CPU ADAPTER -- uses the OFFICIAL `MultiScaleRetention` component
unmodified. The relative-position construction replicates the official
`RetNetRelPos.forward()` math from `torchscale/architecture/retnet.py` (re-
implemented here because importing that architecture module pulls in
`fairscale`, which is NOT installed in this CPU-only environment).

Source (official, never modified):
  upstream/torchscale/torchscale/component/multiscale_retention.py
  upstream/torchscale/torchscale/component/rms_norm.py
  upstream/torchscale/torchscale/component/multiway_network.py
  (relative-position math from upstream/torchscale/torchscale/architecture/retnet.py)

Upstream commit: 4d1e0e82e5adf86dd424f1463192635b73fc8efc (MIT)

Supported execution modes (validated in Objective 3):
  1. Parallel retention      (full-sequence attention with decay mask)
  2. Recurrent retention     (step-by-step recurrent state)
  3. Chunkwise recurrent     (blockwise recurrent state)

The full TorchScale RetNet decoder (torchscale.architecture.retnet.RetNetDecoder)
is DEPENDENCY-GATED / BLOCKED: it imports `from fairscale.nn import ...` and
fairscale is absent. See adapters/retnet_adapter.py FULL_DECODER_BLOCKED note.

This adapter does NOT modify any upstream source.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Isolated path handling: make the official TorchScale package importable
# without touching the upstream checkout.
# ---------------------------------------------------------------------------
_TORCHSCALE_ROOT = Path(
    r"D:\mink_research\praxis_v2_vs_mamba2_retnet_benchmark_20261210\upstream\torchscale"
)
if str(_TORCHSCALE_ROOT) not in sys.path:
    sys.path.insert(0, str(_TORCHSCALE_ROOT))

from torchscale.component.multiscale_retention import (  # noqa: E402
    MultiScaleRetention,
    rotate_every_two,
    theta_shift,
)
from torchscale.component.rms_norm import RMSNorm  # noqa: E402


# ---------------------------------------------------------------------------
# Official relative-position construction (replicated from
# torchscale/architecture/retnet.py :: RetNetRelPos.forward).
#
# NOTE: We deliberately do NOT import torchscale.architecture.retnet because
# its module header executes `from fairscale.nn import checkpoint_wrapper, wrap`,
# which raises ModuleNotFoundError on this CPU-only machine. The math below is
# a verbatim transcription of RetNetRelPos.forward for all three modes.
# ---------------------------------------------------------------------------

def build_retnet_rel_pos(
    slen: int,
    num_heads: int,
    embed_dim: int,
    mode: str = "parallel",
    recurrent_chunk_size: int = 64,
    device=None,
    dtype=torch.float32,
) -> Tuple[Tuple[Tensor, Tensor], object]:
    """Build `rel_pos = ((sin, cos), inner_mask)` for the given mode.

    mode in {"parallel", "recurrent", "chunkwise_recurrent"}.

    Returns ((sin, cos), inner_mask) where:
      - parallel:        inner_mask = decay mask [H, slen, slen]
      - recurrent:       inner_mask = decay.exp() [H]
      - chunkwise:       inner_mask = (inner_mask, cross_decay, query_inner_decay, value_inner_decay)
    """
    angle = 1.0 / (
        10000 ** torch.linspace(0, 1, embed_dim // num_heads // 2, device=device, dtype=dtype)
    )
    angle = angle.unsqueeze(-1).repeat(1, 2).flatten()  # [embed_dim // num_heads]
    decay = torch.log(
        1 - 2 ** (-5 - torch.arange(num_heads, device=device, dtype=dtype))
    )  # [H]

    index = torch.arange(slen, device=device, dtype=dtype)
    sin = torch.sin(index[:, None] * angle[None, :])  # [slen, key_dim]
    cos = torch.cos(index[:, None] * angle[None, :])

    if mode == "recurrent":
        inner_mask = decay.exp()  # [H]
        return (sin, cos), inner_mask

    if mode == "parallel":
        mask = torch.tril(torch.ones(slen, slen, device=device, dtype=dtype))
        mask = torch.masked_fill(
            index[:, None] - index[None, :], ~mask.bool(), float("inf")
        )
        mask = torch.exp(mask * decay[:, None, None])  # [H, slen, slen]
        mask = torch.nan_to_num(mask)
        mask = mask / mask.sum(dim=-1, keepdim=True).sqrt()
        inner_mask = mask  # [H, slen, slen]
        return (sin, cos), inner_mask

    # chunkwise_recurrent
    chunk_size = recurrent_chunk_size
    assert slen % chunk_size == 0, "slen must be divisible by recurrent_chunk_size"
    block_index = torch.arange(chunk_size, device=device, dtype=dtype)
    mask = torch.tril(torch.ones(chunk_size, chunk_size, device=device, dtype=dtype))
    mask = torch.masked_fill(
        block_index[:, None] - block_index[None, :], ~mask.bool(), float("inf")
    )
    mask = torch.exp(mask * decay[:, None, None])  # [H, chunk, chunk]
    mask = torch.nan_to_num(mask)

    value_inner_decay = mask[:, -1] / mask[:, -1].sum(dim=-1, keepdim=True)  # [H, chunk]
    value_inner_decay = value_inner_decay.unsqueeze(-1)  # [H, chunk, 1]
    scale = mask.sum(dim=-1, keepdim=True).sqrt()  # [H, chunk, 1]
    inner_mask_c = mask / scale  # [H, chunk, chunk]

    cross_decay = torch.exp(decay * chunk_size)  # [H]
    query_inner_decay = torch.exp(decay[:, None] * (block_index + 1))  # [H, chunk]
    query_inner_decay = query_inner_decay[:, :, None] / (
        scale / mask[:, -1].sum(dim=-1)[:, None, None]
    )  # [H, chunk, 1]
    cross_decay = cross_decay[:, None, None]  # [H, 1, 1]

    inner_mask = (
        inner_mask_c,
        cross_decay,
        query_inner_decay,
        value_inner_decay,
    )
    return (sin, cos), inner_mask


class RetNetAdapter:
    """Thin wrapper around the official MultiScaleRetention for controlled testing.

    Exposes parallel, recurrent (step-by-step), and chunkwise-recurrent
    execution, plus equivalence testing across modes.
    """

    FULL_DECODER_BLOCKED = (
        "torchscale.architecture.retnet.RetNetDecoder requires fairscale, "
        "which is not installed. Full-decoder tests are BLOCKED."
    )

    def __init__(
        self,
        embed_dim: int,
        value_dim: int,
        num_heads: int,
        gate_fn: str = "swish",
        recurrent_chunk_size: int = 64,
    ) -> None:
        class _Args:
            multiway = False
            layernorm_eps = 1e-6

        self.args = _Args()
        self.embed_dim = embed_dim
        self.value_dim = value_dim
        self.num_heads = num_heads
        self.head_dim = value_dim // num_heads
        self.key_dim = embed_dim // num_heads
        self.scaling = self.key_dim ** -0.5
        self.recurrent_chunk_size = recurrent_chunk_size

        self.retention = MultiScaleRetention(
            self.args, embed_dim, value_dim, num_heads, gate_fn=gate_fn
        )
        self.retention.eval()

    # -- construction -------------------------------------------------------

    def forward_parallel(self, x: Tensor) -> Tensor:
        """Full-sequence parallel retention. x: [B, T, embed_dim]."""
        bsz, tgt_len, _ = x.shape
        rel_pos = build_retnet_rel_pos(
            tgt_len, self.num_heads, self.embed_dim, mode="parallel",
            device=x.device, dtype=x.dtype,
        )
        return self.retention(x, rel_pos, chunkwise_recurrent=False)

    def forward_recurrent(self, x: Tensor) -> Tensor:
        """Step-by-step recurrent retention over the full sequence.

        Runs one token per step with incremental state; equivalent (in exact
        arithmetic) to parallel_forward.

        Position handling: at step t the query/key use RoPE position t, matching
        parallel_forward where position t is encoded by sin[t]/cos[t]. This
        follows RetNetRelPos.recurrent semantics (position = slen - 1) with
        slen = t + 1 so that position = t.

        x: [B, T, embed_dim] -> [B, T, embed_dim].
        """
        bsz, tgt_len, _ = x.shape
        outputs = []
        incremental_state: dict = {}
        for t in range(tgt_len):
            xt = x[:, t : t + 1, :]  # [B, 1, D]
            # RoPE position = t (RetNetRelPos.recurrent: position = slen - 1)
            slen = t + 1
            index = torch.arange(slen, device=x.device, dtype=x.dtype)
            # Build only the sin/cos for the current position t:
            num_heads = self.num_heads
            embed_dim = self.embed_dim
            angle = 1.0 / (
                10000 ** torch.linspace(0, 1, embed_dim // num_heads // 2, device=x.device, dtype=x.dtype)
            )
            angle = angle.unsqueeze(-1).repeat(1, 2).flatten()
            pos = index[-1:]  # [1] -> position t
            sin = torch.sin(pos[:, None] * angle[None, :])  # [1, key_dim]
            cos = torch.cos(pos[:, None] * angle[None, :])
            decay = torch.log(1 - 2 ** (-5 - torch.arange(num_heads, device=x.device, dtype=x.dtype)))
            inner_mask = decay.exp()  # [H]
            rel_pos = ((sin, cos), inner_mask)
            out_t = self.retention(
                xt, rel_pos,
                chunkwise_recurrent=False,
                incremental_state=incremental_state,
            )
            outputs.append(out_t)
        return torch.cat(outputs, dim=1)

    def forward_chunkwise(self, x: Tensor, chunk_size: Optional[int] = None) -> Tensor:
        """Chunkwise recurrent retention.

        x: [B, T, embed_dim], T must be divisible by chunk_size.
        """
        if chunk_size is None:
            chunk_size = self.recurrent_chunk_size
        bsz, tgt_len, _ = x.shape
        assert tgt_len % chunk_size == 0, "tgt_len must be divisible by chunk_size"
        rel_pos = build_retnet_rel_pos(
            tgt_len, self.num_heads, self.embed_dim,
            mode="chunkwise_recurrent",
            recurrent_chunk_size=chunk_size,
            device=x.device, dtype=x.dtype,
        )
        return self.retention(
            x, rel_pos, chunkwise_recurrent=True
        )

    # -- convenience --------------------------------------------------------

    def forward(self, x: Tensor, mode: str = "parallel", **kwargs) -> Tensor:
        if mode == "parallel":
            return self.forward_parallel(x)
        if mode == "recurrent":
            return self.forward_recurrent(x)
        if mode == "chunkwise":
            return self.forward_chunkwise(x, **kwargs)
        raise ValueError(f"unknown mode: {mode}")

    def parameter_count(self) -> dict:
        total = trainable = non_trainable = 0
        per_part: dict[str, int] = {}
        for name, p in self.retention.named_parameters():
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
            "retention_core_only": True,
            "full_decoder_included": False,
        }

    def parameters(self):
        return self.retention.parameters()

    def named_parameters(self):
        return self.retention.named_parameters()

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.retention.parameters():
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()


__all__ = [
    "RetNetAdapter",
    "build_retnet_rel_pos",
    "MultiScaleRetention",
]
