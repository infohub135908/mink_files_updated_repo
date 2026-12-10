"""Common benchmark interface for the three architectures.

This is an ADAPTER layer. It does NOT change any architecture's mathematics.

It deliberately distinguishes two testing levels (Objective 4 / Section 8):

  A. Architecture-core testing:
     - Mamba-2: Mamba2CPUReference (a single mixer block, continuous [B,L,D] in/out,
               no embedding, no vocab output head)
     - RetNet:  MultiScaleRetention (the retention core, continuous [B,T,D] in/out,
               no embedding, no vocab output head, three compute modes)

  B. Complete-model testing:
     - PRAXIS v2: PRAXISV2Model (full language model with tied input/output
               embeddings, token-ID input [B,T], vocab logits [B,T,V])

A retention core or mixer block must NOT be compared against a complete
language model and described as a complete-model comparison. Results are
recorded separately per testing level.

Each concrete adapter exposes:
  - construct(config) -> model
  - configuration record (machine-readable)
  - parameter enumeration / accounting (Objective 5)
  - forward execution
  - loss calculation (where native)
  - backward execution
  - zero_grad
  - state initialization / reset (where natively supported)
  - incremental execution (where natively supported)
  - metadata: architecture, version, source hash/commit, testing level

All experiments run on CPU (torch CPU only).
"""

from __future__ import annotations

import abc
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import torch
from torch import Tensor

# Benchmark adapters (benchmark-specific code, lives in this directory)
from adapters.praxis_v2_adapter import PRAXISV2Adapter, PRAXISV2Config  # noqa: E402
from adapters.mamba2_cpu_reference import Mamba2CPUReference  # noqa: E402
from adapters.retnet_adapter import RetNetAdapter  # noqa: E402

# Source version identifiers (Objective 5 / Section 5 reporting)
PRAXIS_SOURCE = "D:\\mink_research\\mink_prism_total_redesign_20261207\\phase_ix\\src\\praxis_v2.py"
MAMBA2_SOURCE_COMMIT = "e9594ce1c732d97440f0332fdc43170a2294dbfa"
MAMBA2_SOURCE = "upstream/mamba/mamba_ssm/modules/mamba2_simple.py + ssd_minimal.py"
RETNET_SOURCE_COMMIT = "4d1e0e82e5adf86dd424f1463192635b73fc8efc"
RETNET_SOURCE = "upstream/torchscale/torchscale/component/multiscale_retention.py"

FORCE_CPU = True


@dataclass
class BenchmarkConfig:
    """Global benchmark configuration (small, conservative, CPU-safe)."""
    # PRAXIS v2 tiny config (Section 5: start small)
    praxis_vocab_size: int = 16
    praxis_d_model: int = 8
    praxis_layers: int = 4
    praxis_query_heads: int = 2
    praxis_kv_heads: int = 1
    praxis_ffn_hidden: int = 16
    praxis_ffn_hidden_shared: int = 16
    praxis_ctx_rank: int = 4
    praxis_chunk_size: int = 4
    praxis_max_context: int = 64
    praxis_schedule: tuple = ("anchor_kv", "anchor_shared", "kram", "kram")

    # Mamba-2 CPU reference config
    mamba_d_model: int = 16
    mamba_d_state: int = 8
    mamba_d_conv: int = 4
    mamba_expand: int = 2
    mamba_headdim: int = 8
    mamba_ngroups: int = 1
    mamba_chunk_size: int = 4

    # RetNet config
    retnet_embed_dim: int = 16
    retnet_value_dim: int = 16
    retnet_num_heads: int = 4
    retnet_chunk_size: int = 4

    # Test shapes
    batch_size: int = 2
    seq_len: int = 8  # must suit Mamba-2 chunk_size divisibility (padded internally)
    precision: str = "float32"

    torch_threads: int = field(default_factory=lambda: torch.get_num_threads())


@dataclass
class ArchitectureMetadata:
    architecture: str
    version: str
    source: str
    source_commit: Optional[str] = None
    testing_level: str = ""  # "complete_model" or "architecture_core"
    supports_incremental_state: bool = False
    supports_loss: bool = False
    native_input_type: str = ""
    compute_modes: tuple = ()


class ArchitectureInterface(abc.ABC):
    """Abstract common interface. Concrete adapters wrap the real models."""

    def __init__(self, metadata: ArchitectureMetadata) -> None:
        self.metadata = metadata
        self.model = None
        self.config_record: dict[str, Any] = {}

    @abc.abstractmethod
    def construct(self, config: BenchmarkConfig) -> None:
        ...

    @abc.abstractmethod
    def forward(self, inputs: Tensor) -> Tensor:
        ...

    @abc.abstractmethod
    def compute_loss(self, inputs: Tensor, targets: Optional[Tensor] = None) -> Tensor:
        ...

    @abc.abstractmethod
    def backward(self, loss: Tensor) -> None:
        ...

    @abc.abstractmethod
    def zero_grad(self, set_to_none: bool = True) -> None:
        ...

    @abc.abstractmethod
    def parameter_count(self) -> dict:
        ...

    @abc.abstractmethod
    def config_record_dict(self) -> dict:
        ...

    def forward_timed(self, inputs: Tensor) -> tuple[Tensor, float]:
        t0 = time.perf_counter()
        out = self.forward(inputs)
        dt = time.perf_counter() - t0
        return out, dt

    def loss_timed(self, inputs: Tensor, targets: Optional[Tensor] = None) -> tuple[Tensor, float]:
        t0 = time.perf_counter()
        loss = self.compute_loss(inputs, targets)
        dt = time.perf_counter() - t0
        return loss, dt


# ===========================================================================
# PRAXIS v2 — complete model (testing level B)
# ===========================================================================

class PraxisV2Interface(ArchitectureInterface):
    def __init__(self) -> None:
        super().__init__(ArchitectureMetadata(
            architecture="PRAXIS v2",
            version="phase_ix (frozen)",
            source=PRAXIS_SOURCE,
            testing_level="complete_model",
            supports_incremental_state=True,
            supports_loss=True,
            native_input_type="token_ids [B, T] torch.long",
            compute_modes=("forward", "forward_with_state"),
        ))

    def construct(self, config: BenchmarkConfig) -> None:
        cfg = PRAXISV2Config(
            vocab_size=config.praxis_vocab_size,
            d_model=config.praxis_d_model,
            layers=config.praxis_layers,
            query_heads=config.praxis_query_heads,
            kv_heads=config.praxis_kv_heads,
            ffn_hidden=config.praxis_ffn_hidden,
            ffn_hidden_shared=config.praxis_ffn_hidden_shared,
            ctx_rank=config.praxis_ctx_rank,
            chunk_size=config.praxis_chunk_size,
            max_context=config.praxis_max_context,
            backend="math",
            schedule=config.praxis_schedule,
        )
        cfg.validate()
        self.model = PRAXISV2Adapter(cfg)
        self.config_record = self.model.config_to_dict()

    def forward(self, inputs: Tensor) -> Tensor:
        assert self.model is not None, "construct() first"
        return self.model.forward(inputs)

    def forward_with_state(self, inputs: Tensor, state=None):
        assert self.model is not None
        return self.model.forward_with_state(inputs, state=state)

    def compute_loss(self, inputs: Tensor, targets: Optional[Tensor] = None) -> Tensor:
        assert self.model is not None
        return self.model.compute_loss(inputs)

    def backward(self, loss: Tensor) -> None:
        loss.backward()

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.model.zero_grad(set_to_none=set_to_none)

    def parameter_count(self) -> dict:
        return self.model.parameter_count()

    def config_record_dict(self) -> dict:
        return dict(self.config_record)

    def initial_state(self, batch_size: int):
        """PRAXIS v2 starts with no state (state=None)."""
        return None


# ===========================================================================
# Mamba-2 CPU reference — architecture core (testing level A)
# ===========================================================================

class Mamba2Interface(ArchitectureInterface):
    def __init__(self) -> None:
        super().__init__(ArchitectureMetadata(
            architecture="Mamba-2",
            version="CPU reference (mathematical port, not optimized GPU)",
            source=MAMBA2_SOURCE,
            source_commit=MAMBA2_SOURCE_COMMIT,
            testing_level="architecture_core",
            supports_incremental_state=False,
            supports_loss=False,
            native_input_type="continuous [B, L, D] float32",
            compute_modes=("forward",),
        ))

    def construct(self, config: BenchmarkConfig) -> None:
        self.model = Mamba2CPUReference(
            d_model=config.mamba_d_model,
            d_state=config.mamba_d_state,
            d_conv=config.mamba_d_conv,
            expand=config.mamba_expand,
            headdim=config.mamba_headdim,
            ngroups=config.mamba_ngroups,
            chunk_size=config.mamba_chunk_size,
        )
        self.config_record = {
            "d_model": config.mamba_d_model,
            "d_state": config.mamba_d_state,
            "d_conv": config.mamba_d_conv,
            "expand": config.mamba_expand,
            "headdim": config.mamba_headdim,
            "ngroups": config.mamba_ngroups,
            "chunk_size": config.mamba_chunk_size,
            "d_inner": config.mamba_expand * config.mamba_d_model,
            "nheads": (config.mamba_expand * config.mamba_d_model) // config.mamba_headdim,
        }

    def forward(self, inputs: Tensor) -> Tensor:
        assert self.model is not None
        return self.model(inputs)

    def compute_loss(self, inputs: Tensor, targets: Optional[Tensor] = None) -> Tensor:
        # Mixer block has no vocab head; use a simple MSE-like loss for backward testing.
        assert targets is not None, "Mamba-2 core needs a target tensor for loss"
        out = self.forward(inputs)
        return ((out - targets) ** 2).mean()

    def backward(self, loss: Tensor) -> None:
        loss.backward()

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.model.parameters():
            if p.grad is not None:
                p.grad = None if set_to_none else p.grad.zero_()

    def parameter_count(self) -> dict:
        return self.model.parameter_count()

    def config_record_dict(self) -> dict:
        return dict(self.config_record)

    def initial_state(self, batch_size: int) -> None:
        return None  # single forward pass; no exposed incremental state


# ===========================================================================
# RetNet — architecture core (testing level A), three compute modes
# ===========================================================================

class RetNetInterface(ArchitectureInterface):
    def __init__(self) -> None:
        super().__init__(ArchitectureMetadata(
            architecture="RetNet",
            version="TorchScale retention core (official component)",
            source=RETNET_SOURCE,
            source_commit=RETNET_SOURCE_COMMIT,
            testing_level="architecture_core",
            supports_incremental_state=True,
            supports_loss=False,
            native_input_type="continuous [B, T, D] float32",
            compute_modes=("parallel", "recurrent", "chunkwise"),
        ))
        self.mode = "parallel"
        self.chunk_size = None

    def construct(self, config: BenchmarkConfig) -> None:
        self.model = RetNetAdapter(
            embed_dim=config.retnet_embed_dim,
            value_dim=config.retnet_value_dim,
            num_heads=config.retnet_num_heads,
            gate_fn="swish",
            recurrent_chunk_size=config.retnet_chunk_size,
        )
        self.mode = "parallel"
        self.chunk_size = config.retnet_chunk_size
        self.config_record = {
            "embed_dim": config.retnet_embed_dim,
            "value_dim": config.retnet_value_dim,
            "num_heads": config.retnet_num_heads,
            "head_dim": config.retnet_value_dim // config.retnet_num_heads,
            "key_dim": config.retnet_embed_dim // config.retnet_num_heads,
            "chunk_size": config.retnet_chunk_size,
            "note": "retention core only; full decoder BLOCKED (fairscale absent)",
        }

    def set_mode(self, mode: str, chunk_size: Optional[int] = None) -> None:
        assert mode in ("parallel", "recurrent", "chunkwise")
        self.mode = mode
        if chunk_size is not None:
            self.chunk_size = chunk_size

    def forward(self, inputs: Tensor) -> Tensor:
        assert self.model is not None
        if self.mode == "parallel":
            return self.model.forward_parallel(inputs)
        if self.mode == "recurrent":
            return self.model.forward_recurrent(inputs)
        if self.mode == "chunkwise":
            return self.model.forward_chunkwise(inputs, chunk_size=self.chunk_size)
        raise ValueError(self.mode)

    def compute_loss(self, inputs: Tensor, targets: Optional[Tensor] = None) -> Tensor:
        assert targets is not None
        out = self.forward(inputs)
        return ((out - targets) ** 2).mean()

    def backward(self, loss: Tensor) -> None:
        loss.backward()

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.model.parameters():
            if p.grad is not None:
                p.grad = None if set_to_none else p.grad.zero_()

    def parameter_count(self) -> dict:
        return self.model.parameter_count()

    def config_record_dict(self) -> dict:
        return dict(self.config_record)

    def initial_state(self, batch_size: int) -> dict:
        return {}  # recurrent incremental_state dict


def make_interface(architecture: str) -> ArchitectureInterface:
    key = architecture.lower().strip()
    if key in ("praxis", "praxis_v2", "praxisv2"):
        return PraxisV2Interface()
    if key in ("mamba", "mamba2", "mamba-2"):
        return Mamba2Interface()
    if key in ("retnet", "retention"):
        return RetNetInterface()
    raise ValueError(f"unknown architecture: {architecture}")


def cpu_only() -> None:
    """Force PyTorch to CPU (Section 3.1)."""
    torch.set_default_device("cpu")


__all__ = [
    "BenchmarkConfig",
    "ArchitectureMetadata",
    "ArchitectureInterface",
    "PraxisV2Interface",
    "Mamba2Interface",
    "RetNetInterface",
    "make_interface",
    "cpu_only",
    "PRAXIS_SOURCE",
    "MAMBA2_SOURCE_COMMIT",
    "RETNET_SOURCE_COMMIT",
]
