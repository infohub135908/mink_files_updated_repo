"""Stage 2 Track A — Task model: shared embedding + architecture core + readout head.

Per section 7.3:
  - A shared input embedding and task readout head are used for ALL contestants
    at a given tier (identical initialization, vocabulary, dimensions).
  - The head parameters are counted SEPARATELY from architecture-core parameters.
  - The core is the matched architecture (PRAXIS core / Mamba-2 core / RetNet core).
"""

from __future__ import annotations

import sys
from typing import Optional, Tuple

import torch
from torch import Tensor, nn

STAGE2_COMMON = __import__("os").path.dirname(
    __import__("os").path.abspath(__file__)
)
STAGE2_COMMON = __import__("os").path.join(STAGE2_COMMON, "..", "common")
if STAGE2_COMMON not in sys.path:
    sys.path.insert(0, STAGE2_COMMON)

STAGE1_ADAPTERS = r"D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet\adapters"
if STAGE1_ADAPTERS not in sys.path:
    sys.path.insert(0, STAGE1_ADAPTERS)

from benchmark_interface import (  # noqa: E402
    PraxisV2CoreAdapter, PraxisV2CoreConfig,
    Mamba2CoreAdapter, Mamba2CoreConfig,
    RetNetCoreAdapter, RetNetCoreConfig,
)


class TaskLM(nn.Module):
    """Task model: Embedding(task_vocab -> d_model) -> ArchitectureCore ->
    ReadoutHead(d_model -> task_vocab).

    The core is the architecture under test. Embedding and head are the shared
    task interface (counted separately from core parameters).
    """

    def __init__(self, architecture: str, core_config, task_vocab_size: int,
                 seed: int = 0, retnet_mode: str = "parallel") -> None:
        super().__init__()
        self.architecture = architecture
        self.task_vocab_size = task_vocab_size
        torch.manual_seed(seed)
        self.embedding = nn.Embedding(task_vocab_size, core_config_d(core_config))
        torch.manual_seed(seed)
        if architecture == "PRAXIS v2":
            self.core = PraxisV2CoreAdapter(core_config)
        elif architecture == "Mamba-2":
            self.core = Mamba2CoreAdapter(core_config)
        elif architecture == "RetNet":
            self.core = RetNetCoreAdapter(core_config)
            self.core.set_mode(retnet_mode)
        else:
            raise ValueError(architecture)
        d = core_config_d(core_config)
        self.readout = nn.Linear(d, task_vocab_size, bias=False)
        # core parameters (trainable)
        self.core_params = sum(p.numel() for p in self.core.parameters() if p.requires_grad)
        # interface parameters (embedding + readout, counted separately)
        self.interface_params = (
            sum(p.numel() for p in self.embedding.parameters())
            + sum(p.numel() for p in self.readout.parameters())
        )

    def forward(self, input_ids: Tensor, retnet_chunk_size: Optional[int] = None) -> Tensor:
        h = self.embedding(input_ids)
        if self.architecture == "RetNet" and retnet_chunk_size is not None:
            self.core.set_mode(self.core.mode, chunk_size=retnet_chunk_size)
        h = self.core(h)
        logits = self.readout(h)
        return logits

    def parameter_report(self) -> dict:
        return {
            "architecture": self.architecture,
            "core_parameters": self.core_params,
            "interface_parameters": self.interface_params,
            "embedding_parameters": sum(p.numel() for p in self.embedding.parameters()),
            "readout_parameters": sum(p.numel() for p in self.readout.parameters()),
            "total_task_model_parameters": self.core_params + self.interface_params,
        }


def core_config_d(cfg) -> int:
    for attr in ("d_model", "embed_dim"):
        if hasattr(cfg, attr):
            return getattr(cfg, attr)
    raise ValueError("cannot determine core dimension from %r" % (cfg,))


__all__ = ["TaskLM", "core_config_d"]
