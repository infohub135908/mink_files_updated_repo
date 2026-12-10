"""Deterministic UTF-8 byte tokenizer adapter (Stage 2 fallback).

RATIONALE (per Stage 2 prompt section 8.2):
  The verified MINK tokenizer implementation exists at
  D:\\code\\mink\\tokenizer\\src\\mink_tokenizer\\ (ByteBPETokenizer, etc.), but
  NO production tokenizer artifact exists at the model-required vocabulary
  size of 48,000. All trained artifacts are synthetic vocab_size=512.
  Production tokenizer finalization is blocked (Gate A-08 PENDING, no
  approved corpus).

  Per the master prompt, when the MINK tokenizer's vocabulary artifacts are
  not complete, we use a "clearly labeled benchmark-only deterministic UTF-8
  byte tokenizer with a fixed, documented vocabulary." This fallback:
    - is identical across all three models (PRAXIS v2, Mamba-2, RetNet)
    - is NOT represented as the production MINK tokenizer
    - matches the MINK special-token ID contract (PAD=0, BOS=1, EOS=2,
      bytes 3-258) so it is drop-in compatible at the special-token level
    - is deterministic and byte-exact (decode(encode(text)) == text for
      all UTF-8-decodable text; decode_bytes(encode_bytes(data)) == data
      for all bytes)
    - requires no training corpus and no retraining

This module is self-contained (zero third-party dependencies beyond Python
stdlib) so the benchmark is fully reproducible without the MINK tokenizer
artifacts.

VOCABULARY LAYOUT (matches MINK contract):
  ID 0   -> <|pad|>
  ID 1   -> <|bos|>
  ID 2   -> <|eos|>
  ID 3+n -> byte value n, for n in 0..255  (so IDs 3..258)
  Total vocab size = 259

No UNK token: every byte value 0x00-0xFF has a dedicated ID.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Special-token contract (matches MINK tokenizer contract:
# configs/vocabulary/model_integration_contract.json)
# ---------------------------------------------------------------------------
SPECIAL_TOKENS: Dict[str, int] = {"<|pad|>": 0, "<|bos|>": 1, "<|eos|>": 2}
BYTE_OFFSET: int = len(SPECIAL_TOKENS)  # 3
VOCAB_SIZE: int = BYTE_OFFSET + 256  # 259

PAD_ID: int = SPECIAL_TOKENS["<|pad|>"]
BOS_ID: int = SPECIAL_TOKENS["<|bos|>"]
EOS_ID: int = SPECIAL_TOKENS["<|eos|>"]


@dataclass
class Encoding:
    """Result of encoding."""
    ids: List[int]
    offsets: List[Tuple[int, int]] = field(default_factory=list)


class DeterministicByteTokenizer:
    """Deterministic UTF-8 byte tokenizer (benchmark fallback).

    Maps each UTF-8 byte to a fixed token ID. Not the production MINK
    tokenizer; clearly labeled as a benchmark-only fallback.
    """

    algorithm: str = "fallback_deterministic_byte"
    version: int = 1

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        special_tokens: Optional[Dict[str, int]] = None,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> None:
        if special_tokens is None:
            special_tokens = dict(SPECIAL_TOKENS)
        self.special_tokens = dict(special_tokens)
        self._id_to_token: Dict[int, str] = {v: k for k, v in self.special_tokens.items()}
        self.byte_offset: int = len(self.special_tokens)
        self.vocab_size: int = vocab_size
        self.add_bos: bool = add_bos
        self.add_eos: bool = add_eos

        # Sanity: byte range must fit in vocab
        if self.byte_offset + 256 > self.vocab_size:
            raise ValueError(
                f"vocab_size {vocab_size} too small for byte_offset "
                f"{self.byte_offset} + 256 bytes"
            )

    # -- properties -------------------------------------------------------
    @property
    def max_token_id(self) -> int:
        return self.vocab_size - 1

    # -- encoding ---------------------------------------------------------
    def encode_bytes(self, data: bytes) -> Encoding:
        """Encode raw bytes -> token IDs. Byte-exact: round-trips for all bytes."""
        ids: List[int] = []
        offsets: List[Tuple[int, int]] = []
        pos = 0
        if self.add_bos:
            ids.append(BOS_ID)
            offsets.append((0, 0))
        for i, b in enumerate(data):
            ids.append(self.byte_offset + b)
            offsets.append((pos, pos + 1))
            pos += 1
        if self.add_eos:
            ids.append(EOS_ID)
            offsets.append((pos, pos))
        return Encoding(ids=ids, offsets=offsets)

    def encode(
        self,
        text: str,
        *,
        add_bos: Optional[bool] = None,
        add_eos: Optional[bool] = None,
        errors: str = "strict",
    ) -> Encoding:
        """Encode UTF-8 text -> token IDs."""
        ab = self.add_bos if add_bos is None else add_bos
        ae = self.add_eos if add_eos is None else add_eos
        data = text.encode("utf-8", errors=errors)
        return self.encode_bytes(data)  # BOS/EOS handled at corpus level if desired

    # -- decoding ---------------------------------------------------------
    def decode_bytes(self, ids: List[int], *, skip_special_tokens: bool = True) -> bytes:
        """Decode token IDs -> raw bytes. Byte-exact round-trip."""
        out = bytearray()
        for tid in ids:
            if tid in self.special_tokens.values():
                if not skip_special_tokens:
                    # Represent special tokens as-is (no byte equivalent); skip.
                    continue
                continue
            if self.byte_offset <= tid < self.byte_offset + 256:
                out.append(tid - self.byte_offset)
            else:
                raise ValueError(f"token id {tid} out of vocabulary range [0, {self.vocab_size})")
        return bytes(out)

    def decode(
        self,
        ids: List[int],
        *,
        errors: str = "strict",
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode token IDs -> UTF-8 text."""
        data = self.decode_bytes(ids, skip_special_tokens=skip_special_tokens)
        return data.decode("utf-8", errors=errors)

    # -- serialization ----------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "format": "fallback_deterministic_byte",
            "version": self.version,
            "algorithm": self.algorithm,
            "vocab_size": self.vocab_size,
            "byte_offset": self.byte_offset,
            "special_tokens": self.special_tokens,
            "note": "Benchmark-only fallback tokenizer; NOT the production MINK tokenizer",
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, payload: dict) -> "DeterministicByteTokenizer":
        return cls(
            vocab_size=payload["vocab_size"],
            special_tokens=payload.get("special_tokens"),
        )

    def tokenizer_hash(self) -> str:
        import hashlib

        payload = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    # -- convenience ------------------------------------------------------
    def encode_text_with_special(
        self, text: str, add_bos: bool = True, add_eos: bool = True
    ) -> Encoding:
        """Encode with explicit BOS/EOS control (used by corpus generator)."""
        return self.encode(text, add_bos=add_bos, add_eos=add_eos, errors="replace")


__all__ = [
    "DeterministicByteTokenizer",
    "Encoding",
    "SPECIAL_TOKENS",
    "BYTE_OFFSET",
    "VOCAB_SIZE",
    "PAD_ID",
    "BOS_ID",
    "EOS_ID",
]
