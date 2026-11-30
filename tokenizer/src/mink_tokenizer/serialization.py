"""Versioned MINK tokenizer loading without external tokenizer dependencies."""
from __future__ import annotations

import json
from pathlib import Path
from .bpe import ByteBPETokenizer
from .hybrid import MINKHBTTokenizer
from .unigram import ByteUnigramTokenizer


def load_tokenizer(path: str | Path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    algorithm = payload.get("algorithm")
    cls = {"mink_byte_bpe": ByteBPETokenizer, "mink_hbt": MINKHBTTokenizer, "mink_byte_unigram": ByteUnigramTokenizer}.get(algorithm)
    if cls is None: raise ValueError(f"unsupported tokenizer algorithm: {algorithm!r}")
    return cls.from_dict(payload)
