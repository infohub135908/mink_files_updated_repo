"""Configuration system and exact parameter accounting for MINK-PRAXIS."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Literal, Tuple

from src.memory.praxis_blocks import AttentionBackend

BlockKind = Literal["kram", "anchor_kv", "anchor_shared"]


@dataclass
class PRAXISConfig:
    vocab_size: int = 64
    d_model: int = 32
    layers: int = 4
    query_heads: int = 4
    kv_heads: int = 1
    ffn_hidden: int = 43
    ffn_hidden_shared: int = 46
    ctx_rank: int = 16
    chunk_size: int = 16
    max_context: int = 256
    backend: AttentionBackend = "math"
    use_key_ctx: bool = True
    use_delta_rule: bool = True
    use_qk_norm: bool = True
    use_v_res: bool = True
    use_head_gate: bool = False
    use_sequential_ref: bool = False
    schedule: Tuple[BlockKind, ...] = ("kram", "anchor_kv", "anchor_shared", "kram")

    def validate(self) -> None:
        if self.vocab_size < 4:
            raise ValueError("vocab_size must be >= 4")
        if self.d_model % self.query_heads != 0 or self.query_heads % self.kv_heads != 0:
            raise ValueError("invalid head divisibility")
        if (self.d_model // self.query_heads) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if self.layers <= 0 or self.layers % len(self.schedule) != 0:
            raise ValueError(f"layers ({self.layers}) must be a positive multiple of schedule length ({len(self.schedule)})")

    def full_schedule(self) -> Tuple[BlockKind, ...]:
        self.validate()
        return self.schedule * (self.layers // len(self.schedule))

    def to_json(self, path: Path) -> None:
        data = asdict(self)
        data["schedule"] = list(self.schedule)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> "PRAXISConfig":
        data = json.loads(path.read_text(encoding="utf-8"))
        data["schedule"] = tuple(data["schedule"])
        return cls(**data)


def praxis_313m_config(backend: AttentionBackend = "flash_attn") -> PRAXISConfig:
    """300M-class MINK-PRAXIS configuration matched to GQA-313M (313,467,904)."""
    return PRAXISConfig(
        vocab_size=48000,
        d_model=1024,
        layers=24,
        query_heads=16,
        kv_heads=4,
        ffn_hidden=2400,
        ffn_hidden_shared=2400,
        ctx_rank=128,
        chunk_size=64,
        max_context=8192,
        backend=backend,
    )


def praxis_41m_pilot_config(backend: AttentionBackend = "flash_attn") -> PRAXISConfig:
    """41M-class MINK-PRAXIS pilot matched to GQA-41M (41,103,872)."""
    return PRAXISConfig(
        vocab_size=48000,
        d_model=512,
        layers=8,
        query_heads=8,
        kv_heads=2,
        ffn_hidden=752,
        ffn_hidden_shared=752,
        ctx_rank=64,
        chunk_size=64,
        max_context=4096,
        backend=backend,
    )


def praxis_tiny_config(vocab_size: int = 64, max_context: int = 256) -> PRAXISConfig:
    """CPU research scale matched closely to 4-layer GQA control (~37.7K params)."""
    return PRAXISConfig(
        vocab_size=vocab_size,
        d_model=32,
        layers=4,
        query_heads=4,
        kv_heads=1,
        ffn_hidden=43,
        ffn_hidden_shared=46,
        ctx_rank=16,
        chunk_size=16,
        max_context=max_context,
        backend="math",
    )
