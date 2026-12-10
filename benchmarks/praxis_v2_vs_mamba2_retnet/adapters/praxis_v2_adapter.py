"""Benchmark adapter for the frozen PRAXIS v2 implementation.

This adapter imports the ORIGINAL, UNMODIFIED PRAXIS v2 source from its
documented external location and exposes a controlled testing interface.

Source (frozen, never modified):
  D:\\mink_research\\mink_prism_total_redesign_20261207\\phase_ix\\src\\praxis_v2.py

Transitive import dependency tree (all required to reproduce PRAXIS v2):
  praxis_v2.py
    -> src.memory.praxis_blocks  (AnchorLayerState, AttentionBackend, KRAMLayerState)
          -> src.operations.kram_ops  (LowRankKeyContext, RMSNorm, SwiGLU, apply_rope, chunk_kram, sequential_kram)
    -> src.model.praxis_model  (PRAXISState)
          -> src.memory.praxis_blocks  (already listed)
          -> src.model.config  (PRAXISConfig)
          -> src.operations.kram_ops  (already listed)
    -> src.model.config  (PRAXISConfig)  [transitive via praxis_model]
    -> src.operations.kram_ops  (already listed)

Package __init__ files (empty, required for `src.*` imports):
  src/__init__.py, src/memory/__init__.py, src/model/__init__.py, src/operations/__init__.py

Import path requirement:
  D:\\mink_research\\mink_prism_total_redesign_20261207\\ must be on sys.path so that
  the `src` package resolves.

This adapter does NOT modify any frozen source. All path handling is isolated here.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Isolated path handling: make the frozen `src` package importable without
# touching the original package structure or source files.
# ---------------------------------------------------------------------------
_PRAXIS_ROOT = Path(r"D:\mink_research\mink_prism_total_redesign_20261207")
if str(_PRAXIS_ROOT) not in sys.path:
    sys.path.insert(0, str(_PRAXIS_ROOT))

from phase_ix.src.praxis_v2 import (  # noqa: E402  (import after path setup)
    PRAXISV2Config,
    PRAXISV2Model,
    KRAMBlockV2,
    AnchorGQABlockV2,
)


class PRAXISV2Adapter:
    """Thin wrapper around the frozen PRAXISV2Model for controlled testing.

    Exposes construction, forward, stateful forward, loss, and parameter
    accounting without altering the architecture's mathematics.
    """

    def __init__(self, config: PRAXISV2Config) -> None:
        self.config = config
        config.validate()
        self.model = PRAXISV2Model(config)
        self.model.eval()

    @classmethod
    def from_config_dict(cls, cfg_dict: dict) -> "PRAXISV2Adapter":
        config = PRAXISV2Config(**cfg_dict)
        return cls(config)

    @classmethod
    def from_json(cls, path: str | Path) -> "PRAXISV2Adapter":
        config = PRAXISV2Config.from_json(Path(path))
        return cls(config)

    def forward(self, tokens: Tensor) -> Tensor:
        """Standard batched forward: tokens [B, T] -> logits [B, T, V]."""
        return self.model(tokens)

    def forward_with_state(
        self, tokens: Tensor, state: Optional[object] = None
    ) -> Tuple[Tensor, object]:
        """Stateful forward: tokens [B, T] -> (logits [B, T, V], PRAXISState)."""
        return self.model.forward_with_state(tokens, state=state)

    def compute_loss(self, tokens: Tensor) -> Tensor:
        """Next-token cross-entropy loss over [B, T] token IDs."""
        logits = self.model(tokens)
        return F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]),
            tokens[:, 1:].reshape(-1),
        )

    def parameter_count(self) -> dict:
        """Return parameter accounting, explicitly handling tied embeddings.

        PRAXIS v2 ties input and output embeddings via F.linear(hidden,
        embedding.weight) in the forward pass, so the output head has no
        separate parameters. We count each torch.nn.Parameter once to avoid
        double-counting the tied embedding.
        """
        total = 0
        trainable = 0
        non_trainable = 0
        per_block: dict[str, int] = {}
        embedding_params = 0
        for name, p in self.model.named_parameters():
            n = p.numel()
            total += n
            if p.requires_grad:
                trainable += n
            else:
                non_trainable += n
            top = name.split(".")[0] if "." in name else name
            per_block[top] = per_block.get(top, 0) + n
            if top == "embedding":
                embedding_params += n
        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
            "non_trainable_parameters": non_trainable,
            "input_embedding_parameters": embedding_params,
            "output_head_parameters": 0,  # tied to input embedding (no separate head)
            "tied_parameters": embedding_params,
            "parameters_per_top_level_module": per_block,
        }

    def named_parameters(self):
        return self.model.named_parameters()

    def parameters(self):
        return self.model.parameters()

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.model.zero_grad(set_to_none=set_to_none)

    def config_to_dict(self) -> dict:
        d = asdict(self.config)
        d["schedule"] = list(self.config.schedule)
        return d

    def config_to_json(self, path: str | Path) -> None:
        self.config.to_json(Path(path))

    def __repr__(self) -> str:
        return f"PRAXISV2Adapter(config={self.config_to_dict()})"


__all__ = ["PRAXISV2Adapter", "PRAXISV2Config", "PRAXISV2Model"]
