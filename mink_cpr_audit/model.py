"""Small, CPU-oriented MINK-CPR reference implementation.

The code implements the proposal's completed-group clock exactly: a group at
level l (span 2**l) can affect logit t only after its final token is observed.
It is a research reference, not an optimized or production streaming kernel.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass
class CPRConfig:
    vocab_size: int = 64
    d_model: int = 32
    rank: int = 8
    levels: int = 3
    blocks: int = 2
    local_kernel: int = 5
    dropout: float = 0.0


def causal_conv(x: Tensor, conv: nn.Conv1d) -> Tensor:
    """Channel-last, left-padded causal convolution including x[t]."""
    width = conv.kernel_size[0]
    y = F.pad(x.transpose(1, 2), (width - 1, 0))
    return conv(y).transpose(1, 2)


def completed_indices(length: int, span: int, device: torch.device) -> Tuple[Tensor, Tensor]:
    """Return safe gather indices and an availability mask for every t.

    j(t)=floor((t+1)/span)-1.  Invalid indices are changed to zero only after
    recording the mask; callers must multiply invalid outputs by zero.
    """
    t = torch.arange(length, device=device)
    j = torch.div(t + 1, span, rounding_mode="floor") - 1
    available = j >= 0
    return j.clamp_min(0), available


class Bottleneck(nn.Module):
    """Low-rank channel function, r -> d output with a GELU bottleneck."""

    def __init__(self, in_dim: int, d_model: int, rank: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, rank, bias=False)
        self.out_proj = nn.Linear(rank, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.out_proj(F.gelu(self.in_proj(x)))


class PredictivePyramid(nn.Module):
    """The split/predict/detail/update pyramid in proposal section 3.2."""

    def __init__(self, config: CPRConfig) -> None:
        super().__init__()
        d, r = config.d_model, config.rank
        # Matrices are shared over levels; learned scales are small specializers.
        self.predictor = Bottleneck(2 * d, d, r)
        self.updater = Bottleneck(d, d, r)
        self.level_scale = nn.Parameter(torch.ones(config.levels, d))
        self.levels = config.levels

    def forward(self, h: Tensor, use_coarse_update: bool = True) -> Tuple[List[Tensor], List[Tensor], List[Tensor]]:
        details: List[Tensor] = []
        coarses: List[Tensor] = []
        evens: List[Tensor] = []
        current = h
        for level in range(self.levels):
            n = current.shape[1] // 2
            if n == 0:
                break
            paired = current[:, : 2 * n, :]
            even, odd = paired[:, 0::2, :], paired[:, 1::2, :]
            # q_i is a strictly earlier vector at this scale; zero at boundary.
            previous = F.pad(even[:, :-1, :], (0, 0, 1, 0))
            predicted = self.predictor(torch.cat((even, previous), dim=-1))
            detail = odd - predicted
            updated = even + self.updater(detail)
            scale = self.level_scale[level].view(1, 1, -1)
            coarse = (updated if use_coarse_update else even) * scale
            details.append(detail)
            coarses.append(coarse)
            evens.append(even)
            current = coarse
        return details, coarses, evens


class CPRBlock(nn.Module):
    """One causal local path, pyramid, completed-group synthesis and refinement."""

    def __init__(self, config: CPRConfig) -> None:
        super().__init__()
        d = config.d_model
        self.local = nn.Conv1d(d, d, config.local_kernel, bias=False)
        self.pyramid = PredictivePyramid(config)
        self.coarse_read = nn.Linear(d, d, bias=False)
        self.detail_read = nn.Linear(d, d, bias=False)
        self.refine = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.norm = nn.LayerNorm(d)
        self.dropout = nn.Dropout(config.dropout)

    @staticmethod
    def _fixed_random_like(value: Tensor, level: int) -> Tensor:
        """Input-independent positional noise; safe for a randomized-detail ablation."""
        pos = torch.arange(value.shape[1], device=value.device, dtype=value.dtype).view(1, -1, 1)
        channel = torch.arange(value.shape[2], device=value.device, dtype=value.dtype).view(1, 1, -1)
        return torch.sin((pos + 1) * (channel + 1) * (0.173 + level * 0.019)).expand_as(value)

    def forward(
        self,
        h: Tensor,
        detail_mode: Literal["full", "none", "random"] = "full",
        use_coarse_update: bool = True,
        use_synthesis: bool = True,
        collect_stats: bool = False,
    ) -> Tuple[Tensor, Dict[str, List[Tensor]]]:
        local = causal_conv(h, self.local)
        details, coarses, evens = self.pyramid(local, use_coarse_update=use_coarse_update)
        z = local
        stats: Dict[str, List[Tensor]] = {"detail_norm": [], "update_norm": [], "coarse_norm": []}
        if use_synthesis:
            t_len = h.shape[1]
            for level, (detail, coarse, even) in enumerate(zip(details, coarses, evens), start=1):
                index, available = completed_indices(t_len, 2**level, h.device)
                # A level has no entries only if T was too short; keep masked zero.
                index = index.clamp_max(detail.shape[1] - 1)
                gathered_c = coarse[:, index, :] * available.view(1, -1, 1)
                if detail_mode == "none":
                    gathered_d = torch.zeros_like(gathered_c)
                else:
                    source = detail if detail_mode == "full" else self._fixed_random_like(detail, level)
                    gathered_d = source[:, index, :] * available.view(1, -1, 1)
                z = z + self.coarse_read(gathered_c) + self.detail_read(gathered_d)
                if collect_stats:
                    stats["detail_norm"].append(detail.detach().norm(dim=-1).mean())
                    stats["update_norm"].append((coarse - even).detach().norm(dim=-1).mean())
                    stats["coarse_norm"].append(coarse.detach().norm(dim=-1).mean())
        return self.norm(h + self.dropout(self.refine(z))), stats


class MINKCPR(nn.Module):
    """Stacked MINK-CPR language model with tied input/output embeddings."""

    def __init__(self, config: CPRConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList([CPRBlock(config) for _ in range(config.blocks)])
        self.final_norm = nn.LayerNorm(config.d_model)
        self.output_bias = nn.Parameter(torch.zeros(config.vocab_size))

    def forward(
        self,
        tokens: Tensor,
        detail_mode: Literal["full", "none", "random"] = "full",
        use_coarse_update: bool = True,
        use_synthesis: bool = True,
        collect_stats: bool = False,
    ) -> Tuple[Tensor, Dict[str, List[Tensor]]]:
        h = self.embedding(tokens)
        all_stats: Dict[str, List[Tensor]] = {"detail_norm": [], "update_norm": [], "coarse_norm": []}
        for block in self.blocks:
            h, stats = block(h, detail_mode, use_coarse_update, use_synthesis, collect_stats)
            if collect_stats:
                for key in all_stats:
                    all_stats[key].extend(stats[key])
        h = self.final_norm(h)
        return F.linear(h, self.embedding.weight, self.output_bias), all_stats


class CausalTransformer(nn.Module):
    """A small causal Transformer baseline using PyTorch's reference encoder."""

    def __init__(self, vocab_size: int = 64, d_model: int = 32, layers: int = 3, nhead: int = 4, max_length: int = 256) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.position = nn.Embedding(max_length, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=2 * d_model,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.bias = nn.Parameter(torch.zeros(vocab_size))

    def forward(self, tokens: Tensor, **_: object) -> Tuple[Tensor, Dict[str, List[Tensor]]]:
        length = tokens.shape[1]
        if length > self.position.num_embeddings:
            raise ValueError(f"sequence length {length} exceeds positional-table limit")
        mask = torch.triu(torch.ones(length, length, device=tokens.device, dtype=torch.bool), diagonal=1)
        positions = torch.arange(length, device=tokens.device).view(1, -1)
        h = self.encoder(self.embedding(tokens) + self.position(positions), mask=mask, is_causal=True)
        return F.linear(self.norm(h), self.embedding.weight, self.bias), {}


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def next_token_loss(logits: Tensor, tokens: Tensor) -> Tensor:
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1))
