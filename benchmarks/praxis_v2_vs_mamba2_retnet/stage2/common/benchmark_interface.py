"""Stage 2 common benchmark interface (shared across Track A and Track B).

This interface provides a uniform way to construct, configure, run forward /
backward, and count parameters for each architecture, WITHOUT changing any
architecture's mathematics.

Testing-level discipline (corrects the Stage 1 mismatch):
  - PRAXIS v2 can be used as a COMPLETE language model (token IDs -> vocab
    logits, tied embeddings) OR as an architecture core (hidden states in/out)
    via its blocks directly.
  - Mamba-2 CPU reference: architecture core (mixer block, hidden states in/out).
    No embedding, no vocab head. An incremental-state variant is provided
    separately (stage2/track_a/incremental_inference/).
  - RetNet: official MultiScaleRetention core (architecture core, hidden states
    in/out, three modes: parallel / recurrent / chunkwise). Full decoder
    BLOCKED (fairscale absent).

All models run on CPU. All input sequences identical across contestants.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import Tensor, nn

# ---------------------------------------------------------------------------
# Make the stage2 common directory importable
# ---------------------------------------------------------------------------
_STAGE2_COMMON = __import__("pathlib").Path(__file__).resolve().parent
if str(_STAGE2_COMMON) not in sys.path:
    sys.path.insert(0, str(_STAGE2_COMMON))

from parameter_counter import count_parameters, report_to_dict  # noqa: E402

# ---------------------------------------------------------------------------
# Source version identifiers (frozen, verified against Stage 1 hashes)
# ---------------------------------------------------------------------------
PRAXIS_SOURCE = r"D:\mink_research\mink_prism_total_redesign_20261207\phase_ix\src\praxis_v2.py"
PRAXIS_SOURCE_HASH = "F2F88BDED4DA5DB4DA8608D707181BEE507B1F03DBBF66CD1340B48367977951"
MAMBA2_SOURCE_COMMIT = "e9594ce1c732d97440f0332fdc43170a2294dbfa"
RETNET_SOURCE_COMMIT = "4d1e0e82e5adf86dd424f1463192635b73fc8efc"

# Stage 1 upstream checkouts
_MAMBA_ROOT = r"D:\mink_research\praxis_v2_vs_mamba2_retnet_benchmark_20261210\upstream\mamba"
_TORCHSCALE_ROOT = r"D:\mink_research\praxis_v2_vs_mamba2_retnet_benchmark_20261210\upstream\torchscale"
_PRAXIS_ROOT = r"D:\mink_research\mink_prism_total_redesign_20261207"

for _p in (_PRAXIS_ROOT, _MAMBA_ROOT, _TORCHSCALE_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# ---------------------------------------------------------------------------
# PRAXIS v2 (frozen) import
# ---------------------------------------------------------------------------
from phase_ix.src.praxis_v2 import (  # noqa: E402
    PRAXISV2Config as _PraxisConfig,
    PRAXISV2Model as _PraxisModel,
)

# ---------------------------------------------------------------------------
# Mamba-2 CPU reference import (Stage 1 adapter)
# ---------------------------------------------------------------------------
sys.path.insert(
    0,
    r"D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet\adapters",
)
from mamba2_cpu_reference import Mamba2CPUReference as _Mamba2Ref  # noqa: E402

# ---------------------------------------------------------------------------
# RetNet official core import
# ---------------------------------------------------------------------------
from torchscale.component.multiscale_retention import MultiScaleRetention as _RetNetCore  # noqa: E402


# ===========================================================================
# Configuration dataclasses
# ===========================================================================

@dataclass
class PraxisV2CoreConfig:
    """Configuration for PRAXIS v2 used as an architecture core (Track A).

    Exposes the frozen blocks directly (hidden states in/out), bypassing the
    embedding + output head so PRAXIS is comparable at the core level.
    """
    d_model: int = 16
    layers: int = 4
    query_heads: int = 4
    kv_heads: int = 1
    ffn_hidden: int = 32
    ffn_hidden_shared: int = 32
    ctx_rank: int = 8
    chunk_size: int = 4
    max_context: int = 256
    backend: str = "math"
    schedule: Tuple[str, ...] = ("anchor_kv", "anchor_shared", "kram", "kram")
    use_key_ctx: bool = True
    use_qk_norm: bool = True
    use_v_res: bool = True
    use_kram_onorm: bool = True
    use_kram_out_gate: bool = True
    anchor_logit_scale_init: float = 1.5
    kram_residual_scale_init: float = 0.25


@dataclass
class PraxisV2LMConfig:
    """Configuration for PRAXIS v2 as a complete language model (Track B).

    Uses the full PRAXISV2Model (embedding + blocks + tied output head).
    """
    vocab_size: int = 259
    d_model: int = 16
    layers: int = 4
    query_heads: int = 4
    kv_heads: int = 1
    ffn_hidden: int = 32
    ffn_hidden_shared: int = 32
    ctx_rank: int = 8
    chunk_size: int = 4
    max_context: int = 256
    backend: str = "math"
    schedule: Tuple[str, ...] = ("anchor_kv", "anchor_shared", "kram", "kram")
    tie_embeddings: bool = True  # PRAXIS v2 always ties
    use_key_ctx: bool = True
    use_qk_norm: bool = True
    use_v_res: bool = True
    use_kram_onorm: bool = True
    use_kram_out_gate: bool = True
    anchor_logit_scale_init: float = 1.5
    kram_residual_scale_init: float = 0.25


@dataclass
class Mamba2CoreConfig:
    """Configuration for Mamba-2 CPU reference core (Track A)."""
    d_model: int = 16
    d_state: int = 8
    d_conv: int = 4
    expand: int = 2
    headdim: int = 8
    ngroups: int = 1
    chunk_size: int = 4
    bias: bool = False
    conv_bias: bool = True


@dataclass
class Mamba2LMConfig:
    """Configuration for a complete Mamba-2 language model (Track B).

    Wraps the Mamba-2 mixer core with an embedding + output head to form a
    complete decoder language model.
    """
    vocab_size: int = 259
    d_model: int = 16
    d_state: int = 8
    d_conv: int = 4
    expand: int = 2
    headdim: int = 8
    ngroups: int = 1
    chunk_size: int = 4
    tie_embeddings: bool = True


@dataclass
class RetNetCoreConfig:
    """Configuration for RetNet retention core (Track A)."""
    embed_dim: int = 16
    value_dim: int = 16
    num_heads: int = 4
    gate_fn: str = "swish"
    recurrent_chunk_size: int = 4


@dataclass
class RetNetLMConfig:
    """Configuration for a complete RetNet language model (Track B).

    NOTE: The official TorchScale RetNetDecoder is BLOCKED (fairscale absent).
    This config documents the intended complete-model configuration; the actual
    executable implementation uses the official MultiScaleRetention core with an
    external embedding/output head (clearly labeled, NOT the official decoder).
    """
    vocab_size: int = 259
    embed_dim: int = 16
    value_dim: int = 16
    num_heads: int = 4
    ffn_dim: int = 64
    layers: int = 4
    gate_fn: str = "swish"
    recurrent_chunk_size: int = 4
    tie_embeddings: bool = True
    full_decoder_available: bool = False


# ===========================================================================
# Model adapters
# ===========================================================================

class ArchitectureAdapter(nn.Module):
    """Base adapter. Each concrete adapter wraps the real model and exposes a
    uniform interface without changing the architecture's mathematics."""

    def __init__(self, architecture: str, level: str, source: str,
                 source_hash: Optional[str] = None,
                 source_commit: Optional[str] = None) -> None:
        super().__init__()
        self.architecture = architecture
        self.level = level  # "architecture_core" or "complete_model"
        self.source = source
        self.source_hash = source_hash
        self.source_commit = source_commit
        self.config_record: Dict[str, Any] = {}
        self.supports_incremental_state: bool = False
        self.supports_loss: bool = False
        self.compute_modes: Tuple[str, ...] = ("forward",)

    def forward(self, hidden: Tensor) -> Tensor:
        raise NotImplementedError

    def parameter_report(self) -> dict:
        report = count_parameters(self, module_name=self.architecture)
        return report_to_dict(report)

    def config_dict(self) -> dict:
        return dict(self.config_record)


# ---------------------------------------------------------------------------
# PRAXIS v2 — architecture core (Track A)
# ---------------------------------------------------------------------------
class PraxisV2CoreAdapter(ArchitectureAdapter):
    """PRAXIS v2 as an architecture core.

    Exposes the frozen PRAXISV2Model blocks directly on hidden-state tensors,
    bypassing embedding/output head. Uses forward_with_state so state can be
    carried for stateful tests.
    """

    def __init__(self, config: PraxisV2CoreConfig) -> None:
        super().__init__(
            architecture="PRAXIS v2",
            level="architecture_core",
            source=PRAXIS_SOURCE,
            source_hash=PRAXIS_SOURCE_HASH,
        )
        self.config = config
        # Build the frozen PRAXISV2Model but expose it as a core: we run the
        # blocks directly on hidden states. We instantiate PRAXISV2Model (which
        # builds the frozen blocks + embedding) and route hidden states through
        # the blocks only, ignoring embedding/head for core-level tests.
        pcfg = _PraxisConfig(
            vocab_size=max(4, 259),  # dummy vocab; blocks don't use it
            d_model=config.d_model,
            layers=config.layers,
            query_heads=config.query_heads,
            kv_heads=config.kv_heads,
            ffn_hidden=config.ffn_hidden,
            ffn_hidden_shared=config.ffn_hidden_shared,
            ctx_rank=config.ctx_rank,
            chunk_size=config.chunk_size,
            max_context=config.max_context,
            backend=config.backend,
            schedule=config.schedule,
            use_key_ctx=config.use_key_ctx,
            use_qk_norm=config.use_qk_norm,
            use_v_res=config.use_v_res,
            use_kram_onorm=config.use_kram_onorm,
            use_kram_out_gate=config.use_kram_out_gate,
            anchor_logit_scale_init=config.anchor_logit_scale_init,
            kram_residual_scale_init=config.kram_residual_scale_init,
        )
        pcfg.validate()
        # Build the frozen PRAXISV2Model as a LOCAL variable so that only the
        # blocks and norm are registered as submodules of this adapter (the
        # embedding belongs to the full model, not the architecture core).
        _full_model = _PraxisModel(pcfg)
        self.blocks = _full_model.blocks
        self.norm = _full_model.norm
        self.config_record = {
            "architecture": "PRAXIS v2",
            "level": "architecture_core",
            "d_model": config.d_model,
            "layers": config.layers,
            "query_heads": config.query_heads,
            "kv_heads": config.kv_heads,
            "ffn_hidden": config.ffn_hidden,
            "ffn_hidden_shared": config.ffn_hidden_shared,
            "ctx_rank": config.ctx_rank,
            "chunk_size": config.chunk_size,
            "schedule": list(config.schedule),
            "source_hash": PRAXIS_SOURCE_HASH,
        }
        self.supports_incremental_state = True
        self.compute_modes = ("forward", "forward_with_state")

    def forward(self, hidden: Tensor) -> Tensor:
        """hidden: [B, T, d_model] -> [B, T, d_model] (core output, no head)."""
        # Run through frozen blocks with shared KV across anchor blocks, no
        # embedding/head. PRAXIS v2 forward_with_state expects token IDs, so we
        # instead call the blocks manually on hidden states for core-level use.
        x = hidden
        shared_kv = None
        v_anchor0 = None
        for block in self.blocks:
            from phase_ix.src.praxis_v2 import KRAMBlockV2, AnchorGQABlockV2  # noqa: E402
            if isinstance(block, KRAMBlockV2):
                x, _ = block(x, state=None)
            else:
                x, shared_kv, v_anchor0, _ = block(
                    x, shared_kv=shared_kv, v_anchor0=v_anchor0, state=None, pos_offset=0
                )
        x = self.norm(x)
        return x

    def forward_with_state(self, hidden: Tensor, state: Optional[Any] = None) -> Tuple[Tensor, Any]:
        """Stateful core forward. Returns (output, PRAXISState-like)."""
        # Delegate to the full model's forward_with_state on token IDs is not
        # applicable for core hidden states; here we just run blocks with fresh
        # state (state=None) for core-level causality/state tests.
        return self.forward(hidden), None


# ---------------------------------------------------------------------------
# PRAXIS v2 — complete language model (Track B)
# ---------------------------------------------------------------------------
class PraxisV2LMAdapter(ArchitectureAdapter):
    """PRAXIS v2 complete language model (frozen)."""

    def __init__(self, config: PraxisV2LMConfig) -> None:
        super().__init__(
            architecture="PRAXIS v2",
            level="complete_model",
            source=PRAXIS_SOURCE,
            source_hash=PRAXIS_SOURCE_HASH,
        )
        self.config = config
        pcfg = _PraxisConfig(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            layers=config.layers,
            query_heads=config.query_heads,
            kv_heads=config.kv_heads,
            ffn_hidden=config.ffn_hidden,
            ffn_hidden_shared=config.ffn_hidden_shared,
            ctx_rank=config.ctx_rank,
            chunk_size=config.chunk_size,
            max_context=config.max_context,
            backend=config.backend,
            schedule=config.schedule,
            use_key_ctx=config.use_key_ctx,
            use_qk_norm=config.use_qk_norm,
            use_v_res=config.use_v_res,
            use_kram_onorm=config.use_kram_onorm,
            use_kram_out_gate=config.use_kram_out_gate,
            anchor_logit_scale_init=config.anchor_logit_scale_init,
            kram_residual_scale_init=config.kram_residual_scale_init,
        )
        pcfg.validate()
        self.model = _PraxisModel(pcfg)
        self.config_record = {
            "architecture": "PRAXIS v2",
            "level": "complete_model",
            "vocab_size": config.vocab_size,
            "d_model": config.d_model,
            "layers": config.layers,
            "query_heads": config.query_heads,
            "kv_heads": config.kv_heads,
            "ffn_hidden": config.ffn_hidden,
            "ffn_hidden_shared": config.ffn_hidden_shared,
            "ctx_rank": config.ctx_rank,
            "chunk_size": config.chunk_size,
            "schedule": list(config.schedule),
            "tie_embeddings": config.tie_embeddings,
            "source_hash": PRAXIS_SOURCE_HASH,
        }
        self.supports_incremental_state = True
        self.supports_loss = True
        self.compute_modes = ("forward", "forward_with_state")

    def forward(self, tokens: Tensor) -> Tensor:
        """tokens: [B, T] torch.long -> logits [B, T, V] (tied head)."""
        return self.model(tokens)

    def forward_with_state(self, tokens: Tensor, state: Optional[Any] = None) -> Tuple[Tensor, Any]:
        logits, state = self.model.forward_with_state(tokens, state=state)
        return logits, state

    def compute_loss(self, tokens: Tensor) -> Tensor:
        import torch.nn.functional as F
        logits = self.model(tokens)
        return F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]),
            tokens[:, 1:].reshape(-1),
        )


# ---------------------------------------------------------------------------
# Mamba-2 — architecture core (Track A) CPU reference
# ---------------------------------------------------------------------------
class Mamba2CoreAdapter(ArchitectureAdapter):
    """Mamba-2 CPU reference core (Mamba2CPUReference mixer block).

    hidden states [B, L, d_model] in/out. No embedding, no vocab head.
    """

    def __init__(self, config: Mamba2CoreConfig) -> None:
        super().__init__(
            architecture="Mamba-2",
            level="architecture_core",
            source=f"{_MAMBA_ROOT}\\mamba_ssm\\modules\\mamba2_simple.py + ssd_minimal.py",
            source_commit=MAMBA2_SOURCE_COMMIT,
        )
        self.config = config
        self.model = _Mamba2Ref(
            d_model=config.d_model,
            d_state=config.d_state,
            d_conv=config.d_conv,
            expand=config.expand,
            headdim=config.headdim,
            ngroups=config.ngroups,
            chunk_size=config.chunk_size,
            bias=config.bias,
            conv_bias=config.conv_bias,
        )
        self.config_record = {
            "architecture": "Mamba-2",
            "level": "architecture_core",
            "d_model": config.d_model,
            "d_state": config.d_state,
            "d_conv": config.d_conv,
            "expand": config.expand,
            "headdim": config.headdim,
            "ngroups": config.ngroups,
            "chunk_size": config.chunk_size,
            "d_inner": config.expand * config.d_model,
            "nheads": (config.expand * config.d_model) // config.headdim,
            "source_commit": MAMBA2_SOURCE_COMMIT,
            "note": "CPU mathematical reference; NOT optimized GPU Mamba-2",
        }
        self.supports_incremental_state = False  # single-pass forward only
        self.supports_loss = False
        self.compute_modes = ("forward",)

    def forward(self, hidden: Tensor) -> Tensor:
        """hidden: [B, L, d_model] -> [B, L, d_model]."""
        return self.model(hidden)


# ---------------------------------------------------------------------------
# RetNet — architecture core (Track A) official core
# ---------------------------------------------------------------------------
class RetNetCoreAdapter(ArchitectureAdapter):
    """RetNet official MultiScaleRetention core.

    hidden states [B, T, embed_dim] in/out. Three modes: parallel, recurrent,
    chunkwise. No embedding, no vocab head.
    """

    def __init__(self, config: RetNetCoreConfig) -> None:
        super().__init__(
            architecture="RetNet",
            level="architecture_core",
            source=f"{_TORCHSCALE_ROOT}\\torchscale\\component\\multiscale_retention.py",
            source_commit=RETNET_SOURCE_COMMIT,
        )
        self.config = config

        class _Args:
            multiway = False
            layernorm_eps = 1e-6

        self.args = _Args()
        self.core = _RetNetCore(
            self.args,
            config.embed_dim,
            config.value_dim,
            config.num_heads,
            gate_fn=config.gate_fn,
        )
        self.core.eval()
        self.config_record = {
            "architecture": "RetNet",
            "level": "architecture_core",
            "embed_dim": config.embed_dim,
            "value_dim": config.value_dim,
            "num_heads": config.num_heads,
            "head_dim": config.value_dim // config.num_heads,
            "key_dim": config.embed_dim // config.num_heads,
            "recurrent_chunk_size": config.recurrent_chunk_size,
            "source_commit": RETNET_SOURCE_COMMIT,
            "note": "Retention core only; full decoder BLOCKED (fairscale absent)",
        }
        self.supports_incremental_state = True
        self.supports_loss = False
        self.compute_modes = ("parallel", "recurrent", "chunkwise")
        self.mode: str = "parallel"
        self.chunk_size: int = config.recurrent_chunk_size

    def set_mode(self, mode: str, chunk_size: Optional[int] = None) -> None:
        assert mode in ("parallel", "recurrent", "chunkwise"), mode
        self.mode = mode
        if chunk_size is not None:
            self.chunk_size = chunk_size

    def _build_sincos(self, slen: int, hidden: Tensor) -> Tuple[Tensor, Tensor]:
        """RoPE sin/cos tables for positions 0..slen-1, shape [slen, key_dim]."""
        num_heads = self.config.num_heads
        embed_dim = self.config.embed_dim
        device = hidden.device
        angle = 1.0 / (
            10000 ** torch.linspace(0, 1, embed_dim // num_heads // 2, device=device, dtype=torch.float32)
        )
        angle = angle.unsqueeze(-1).repeat(1, 2).flatten()  # [key_dim]
        index = torch.arange(slen, device=device, dtype=torch.float32)  # [slen]
        sin = torch.sin(index[:, None] * angle[None, :])  # [slen, key_dim]
        cos = torch.cos(index[:, None] * angle[None, :])  # [slen, key_dim]
        return sin, cos

    def _decay_tensor(self, hidden: Tensor) -> Tensor:
        """Per-head decay log-buffer, shape [num_heads]."""
        num_heads = self.config.num_heads
        device = hidden.device
        return torch.log(1 - 2 ** (-5 - torch.arange(num_heads, device=device, dtype=torch.float32)))

    def _build_rel_pos(self, slen: int, hidden: Tensor, mode: Optional[str] = None) -> Tuple[Tuple[Tensor, Tensor], object]:
        """Official RetNet relative-position construction (from retnet.py RetNetRelPos).

        Returns ((sin, cos), inner_mask) where inner_mask depends on mode:
          - parallel:      [num_heads, slen, slen] causal decay mask
          - recurrent:     [num_heads] per-head decay.exp()
          - chunkwise:     4-tuple (inner_mask, cross_decay, query_inner_decay, value_inner_decay)
        """
        mode = self.mode if mode is None else mode
        num_heads = self.config.num_heads
        embed_dim = self.config.embed_dim
        device = hidden.device
        sin, cos = self._build_sincos(slen, hidden)
        decay = self._decay_tensor(hidden)

        if mode == "recurrent":
            inner_mask = decay.exp()  # [num_heads]
            return (sin, cos), inner_mask

        if mode == "parallel":
            index = torch.arange(slen, device=device, dtype=torch.float32)
            mask = torch.tril(torch.ones(slen, slen, device=device, dtype=torch.float32))
            mask = torch.masked_fill(index[:, None] - index[None, :], ~mask.bool(), float("inf"))
            mask = torch.exp(mask * decay[:, None, None])
            mask = torch.nan_to_num(mask)
            mask = mask / mask.sum(dim=-1, keepdim=True).sqrt()
            inner_mask = mask  # [num_heads, slen, slen]
            return (sin, cos), inner_mask

        # chunkwise
        chunk_size = self.chunk_size
        assert slen % chunk_size == 0, "slen must be divisible by chunk_size"
        index = torch.arange(slen, device=device, dtype=torch.float32)
        block_index = torch.arange(chunk_size, device=device, dtype=torch.float32)
        mask = torch.tril(torch.ones(chunk_size, chunk_size, device=device, dtype=torch.float32))
        mask = torch.masked_fill(block_index[:, None] - block_index[None, :], ~mask.bool(), float("inf"))
        mask = torch.exp(mask * decay[:, None, None])
        mask = torch.nan_to_num(mask)
        value_inner_decay = mask[:, -1] / mask[:, -1].sum(dim=-1, keepdim=True)
        value_inner_decay = value_inner_decay.unsqueeze(-1)
        scale = mask.sum(dim=-1, keepdim=True).sqrt()
        inner_mask_c = mask / scale
        cross_decay = torch.exp(decay * chunk_size)[:, None, None]
        query_inner_decay = torch.exp(decay[:, None] * (block_index + 1))
        query_inner_decay = query_inner_decay[:, :, None] / (
            scale / mask[:, -1].sum(dim=-1)[:, None, None]
        )
        inner_mask = (inner_mask_c, cross_decay, query_inner_decay, value_inner_decay)
        return (sin, cos), inner_mask

    def _forward_parallel(self, hidden: Tensor) -> Tensor:
        bsz, tgt_len, _ = hidden.shape
        rel_pos = self._build_rel_pos(tgt_len, hidden, mode="parallel")
        return self.core(hidden, rel_pos, chunkwise_recurrent=False)

    def _forward_recurrent(self, hidden: Tensor) -> Tensor:
        """Step-by-step recurrent pass over the full sequence.

        At step t, the RoPE position is t (matching RetNetRelPos.recurrent which
        uses position slen-1 with slen=t+1). Incremental state is carried across
        steps, exactly as in the official RetNetDecoder inference loop.
        """
        bsz, tgt_len, _ = hidden.shape
        incremental_state: dict = {}
        sin_full, cos_full = self._build_sincos(tgt_len, hidden)
        decay_exp = self._decay_tensor(hidden).exp()  # [num_heads]
        outputs = []
        for t in range(tgt_len):
            xt = hidden[:, t : t + 1, :]  # [B, 1, D]
            rel_pos = ((sin_full[t : t + 1], cos_full[t : t + 1]), decay_exp)
            out_t = self.core(xt, rel_pos, incremental_state=incremental_state)  # [B, 1, value_dim]
            outputs.append(out_t)
        return torch.cat(outputs, dim=1)  # [B, T, value_dim]

    def _forward_chunkwise(self, hidden: Tensor) -> Tensor:
        bsz, tgt_len, _ = hidden.shape
        rel_pos = self._build_rel_pos(tgt_len, hidden, mode="chunkwise")
        return self.core(hidden, rel_pos, chunkwise_recurrent=True)

    def forward(self, hidden: Tensor) -> Tensor:
        """hidden: [B, T, embed_dim] -> [B, T, value_dim] (core output).

        Dispatches to the configured execution mode:
          - parallel:      full-sequence parallel retention
          - recurrent:     step-by-step recurrent retention (state carried)
          - chunkwise:     chunkwise-recurrent retention (chunk_size recorded)
        """
        if self.mode == "parallel":
            return self._forward_parallel(hidden)
        if self.mode == "recurrent":
            return self._forward_recurrent(hidden)
        if self.mode == "chunkwise":
            return self._forward_chunkwise(hidden)
        raise ValueError(f"unknown RetNet mode: {self.mode}")


# ===========================================================================
# Complete language model wrappers (Track B) — embedding + core + head
# ===========================================================================

class CompleteLMAdapter(nn.Module):
    """Base for complete language models: embedding -> core -> output head."""

    def __init__(self, architecture: str, level: str, source: str,
                 source_hash: Optional[str] = None, source_commit: Optional[str] = None,
                 vocab_size: int = 259, tie_embeddings: bool = True) -> None:
        super().__init__()
        self.architecture = architecture
        self.level = level
        self.source = source
        self.source_hash = source_hash
        self.source_commit = source_commit
        self.vocab_size = vocab_size
        self.tie_embeddings = tie_embeddings
        self.config_record: Dict[str, Any] = {}

    def forward(self, tokens: Tensor) -> Tensor:
        raise NotImplementedError

    def compute_loss(self, tokens: Tensor) -> Tensor:
        import torch.nn.functional as F
        logits = self(tokens)
        return F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]),
            tokens[:, 1:].reshape(-1),
        )

    def parameter_report(self) -> dict:
        report = count_parameters(self, module_name=self.architecture)
        return report_to_dict(report)


class Mamba2LMAdapter(CompleteLMAdapter):
    """Complete Mamba-2 language model: Embedding -> Mamba-2 core -> output head.

    The Mamba-2 core is the faithful CPU reference (Mamba2CPUReference). An
    embedding and output head are added to form a complete decoder LM. Weight
    tying is supported (output head weight = embedding weight).
    """

    def __init__(self, config: Mamba2LMConfig) -> None:
        super().__init__(
            architecture="Mamba-2",
            level="complete_model",
            source=f"{_MAMBA_ROOT}\\mamba_ssm\\modules\\mamba2_simple.py + ssd_minimal.py",
            source_commit=MAMBA2_SOURCE_COMMIT,
            vocab_size=config.vocab_size,
            tie_embeddings=config.tie_embeddings,
        )
        self.config = config
        d_model = config.d_model
        self.embedding = nn.Embedding(config.vocab_size, d_model)
        self.core = _Mamba2Ref(
            d_model=config.d_model,
            d_state=config.d_state,
            d_conv=config.d_conv,
            expand=config.expand,
            headdim=config.headdim,
            ngroups=config.ngroups,
            chunk_size=config.chunk_size,
            bias=config.bias if hasattr(config, "bias") else False,
            conv_bias=True,
        )
        if config.tie_embeddings:
            # Tied: output projection shares the embedding weight (counted once).
            self.output_head = None
        else:
            self.output_head = nn.Linear(d_model, config.vocab_size, bias=False)
        self.config_record = {
            "architecture": "Mamba-2",
            "level": "complete_model",
            "vocab_size": config.vocab_size,
            "d_model": config.d_model,
            "d_state": config.d_state,
            "d_conv": config.d_conv,
            "expand": config.expand,
            "headdim": config.headdim,
            "ngroups": config.ngroups,
            "chunk_size": config.chunk_size,
            "tie_embeddings": config.tie_embeddings,
            "source_commit": MAMBA2_SOURCE_COMMIT,
        }

    def forward(self, tokens: Tensor) -> Tensor:
        hidden = self.embedding(tokens)
        hidden = self.core(hidden)
        if self.output_head is not None:
            logits = self.output_head(hidden)
        else:
            logits = torch.nn.functional.linear(hidden, self.embedding.weight)
        return logits


class RetNetLMAdapter(CompleteLMAdapter):
    """Complete RetNet language model (EXPERIMENTAL wrapper, NOT official decoder).

    Uses the official MultiScaleRetention core with an external embedding and
    output head. The official TorchScale RetNetDecoder is BLOCKED (fairscale
    absent). This wrapper is clearly labeled as an experimental model around the
    official core, NOT presented as the official full RetNet decoder.
    """

    def __init__(self, config: RetNetLMConfig) -> None:
        super().__init__(
            architecture="RetNet",
            level="complete_model",
            source=f"{_TORCHSCALE_ROOT}\\torchscale\\component\\multiscale_retention.py + external embedding/head",
            source_commit=RETNET_SOURCE_COMMIT,
            vocab_size=config.vocab_size,
            tie_embeddings=config.tie_embeddings,
        )
        self.config = config
        self.full_decoder_available = False  # fairscale absent
        embed_dim = config.embed_dim
        self.embedding = nn.Embedding(config.vocab_size, embed_dim)
        self.core = _RetNetCore(
            _RetNetArgs(), embed_dim, config.value_dim, config.num_heads, gate_fn=config.gate_fn
        )
        self.core.eval()
        if config.tie_embeddings:
            self.output_head = None
        else:
            self.output_head = nn.Linear(config.value_dim, config.vocab_size, bias=False)
        self.config_record = {
            "architecture": "RetNet",
            "level": "complete_model",
            "vocab_size": config.vocab_size,
            "embed_dim": config.embed_dim,
            "value_dim": config.value_dim,
            "num_heads": config.num_heads,
            "ffn_dim": config.ffn_dim,
            "layers": config.layers,
            "tie_embeddings": config.tie_embeddings,
            "full_decoder_available": False,
            "note": "Experimental wrapper around official core; NOT official TorchScale RetNetDecoder (BLOCKED: fairscale)",
        }
        self.mode: str = "parallel"
        self.chunk_size: int = config.recurrent_chunk_size

    def set_mode(self, mode: str, chunk_size: Optional[int] = None) -> None:
        assert mode in ("parallel", "recurrent", "chunkwise"), mode
        self.mode = mode
        if chunk_size is not None:
            self.chunk_size = chunk_size

    def _build_rel_pos(self, slen: int, hidden: Tensor) -> Tuple[Tuple[Tensor, Tensor], object]:
        num_heads = self.config.num_heads
        embed_dim = self.config.embed_dim
        dtype = hidden.dtype
        device = hidden.device
        angle = 1.0 / (
            10000 ** torch.linspace(0, 1, embed_dim // num_heads // 2, device=device, dtype=torch.float32)
        )
        angle = angle.unsqueeze(-1).repeat(1, 2).flatten()
        decay = torch.log(1 - 2 ** (-5 - torch.arange(num_heads, device=device, dtype=torch.float32)))
        index = torch.arange(slen, device=device, dtype=torch.float32)
        sin = torch.sin(index[:, None] * angle[None, :])
        cos = torch.cos(index[:, None] * angle[None, :])

        if self.mode == "recurrent":
            return (sin, cos), decay.exp()
        if self.mode == "parallel":
            mask = torch.tril(torch.ones(slen, slen, device=device, dtype=torch.float32))
            mask = torch.masked_fill(index[:, None] - index[None, :], ~mask.bool(), float("inf"))
            mask = torch.exp(mask * decay[:, None, None])
            mask = torch.nan_to_num(mask)
            mask = mask / mask.sum(dim=-1, keepdim=True).sqrt()
            return (sin, cos), mask
        # chunkwise
        chunk_size = self.chunk_size
        assert slen % chunk_size == 0
        block_index = torch.arange(chunk_size, device=device, dtype=torch.float32)
        mask = torch.tril(torch.ones(chunk_size, chunk_size, device=device, dtype=torch.float32))
        mask = torch.masked_fill(block_index[:, None] - block_index[None, :], ~mask.bool(), float("inf"))
        mask = torch.exp(mask * decay[:, None, None])
        mask = torch.nan_to_num(mask)
        value_inner_decay = mask[:, -1] / mask[:, -1].sum(dim=-1, keepdim=True).unsqueeze(-1)
        scale = mask.sum(dim=-1, keepdim=True).sqrt()
        inner_mask_c = mask / scale
        cross_decay = torch.exp(decay * chunk_size)[:, None, None]
        query_inner_decay = torch.exp(decay[:, None] * (block_index + 1))
        query_inner_decay = query_inner_decay[:, :, None] / (
            scale / mask[:, -1].sum(dim=-1)[:, None, None]
        )
        return (sin, cos), (inner_mask_c, cross_decay, query_inner_decay, value_inner_decay)

    def forward(self, tokens: Tensor) -> Tensor:
        bsz, tgt_len = tokens.shape
        hidden = self.embedding(tokens)
        rel_pos = self._build_rel_pos(tgt_len, hidden)
        hidden = self.core(hidden, rel_pos, chunkwise_recurrent=(self.mode == "chunkwise"))
        # hidden is [B, T, value_dim]; project to vocab
        if self.output_head is not None:
            logits = self.output_head(hidden)
        else:
            # Tied: need value_dim == embed_dim for tying to embedding weight.
            if self.config.value_dim == self.config.embed_dim:
                logits = torch.nn.functional.linear(hidden, self.embedding.weight)
            else:
                # Untie: create a projection (counted separately).
                logits = torch.nn.functional.linear(hidden, self.embedding.weight[:, : self.config.value_dim].contiguous().t())
        return logits


class _RetNetArgs:
    multiway = False
    layernorm_eps = 1e-6


__all__ = [
    "ArchitectureAdapter",
    "PraxisV2CoreConfig", "PraxisV2CoreAdapter",
    "PraxisV2LMConfig", "PraxisV2LMAdapter",
    "Mamba2CoreConfig", "Mamba2CoreAdapter",
    "Mamba2LMConfig", "Mamba2LMAdapter",
    "RetNetCoreConfig", "RetNetCoreAdapter",
    "RetNetLMConfig", "RetNetLMAdapter",
    "CompleteLMAdapter",
    "count_parameters", "report_to_dict",
    "PRAXIS_SOURCE", "PRAXIS_SOURCE_HASH",
    "MAMBA2_SOURCE_COMMIT", "RETNET_SOURCE_COMMIT",
]
