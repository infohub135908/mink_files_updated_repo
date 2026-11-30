"""Lossless native byte-level BPE reference implementation.

This module intentionally uses no external tokenizer library or vocabulary. It is
designed for transparent correctness experiments, not yet for production speed.
"""
from __future__ import annotations

import base64
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

SERIALIZATION_VERSION = 1
SPECIAL_TOKENS = {"<|pad|>": 0, "<|bos|>": 1, "<|eos|>": 2}
BYTE_OFFSET = len(SPECIAL_TOKENS)


@dataclass(frozen=True)
class Encoding:
    ids: list[int]
    offsets: list[tuple[int, int]]  # Raw byte offsets; special tokens use (-1, -1).


def _b64(value: bytes) -> str:
    return base64.b64encode(value).decode("ascii")


def _unb64(value: str) -> bytes:
    return base64.b64decode(value.encode("ascii"), validate=True)


class ByteBPETokenizer:
    """Custom byte BPE with a fixed 256-byte fallback alphabet.

    IDs 0..2 are explicit control tokens. IDs 3..258 map to bytes 0..255.
    Learned IDs are contiguous and preserve arbitrary byte sequences exactly.
    """

    algorithm = "mink_byte_bpe"

    def __init__(self, pieces: Sequence[bytes] | None = None, merges: Sequence[tuple[int, int, int]] = ()):
        self.pieces = list(pieces) if pieces is not None else [bytes((i,)) for i in range(256)]
        if len(self.pieces) < 256 or any(self.pieces[i] != bytes((i,)) for i in range(256)):
            raise ValueError("the first 256 learned slots must be the canonical byte alphabet")
        self.merges = [tuple(map(int, merge)) for merge in merges]
        self._pair_to_id = {(left, right): result for left, right, result in self.merges}
        self._validate()

    @property
    def vocab_size(self) -> int:
        return BYTE_OFFSET + len(self.pieces)

    @property
    def max_token_id(self) -> int:
        return self.vocab_size - 1

    @property
    def special_tokens(self) -> dict[str, int]:
        return dict(SPECIAL_TOKENS)

    def _validate(self) -> None:
        expected = BYTE_OFFSET + 256
        for left, right, result in self.merges:
            if result != expected or not (BYTE_OFFSET <= left < result and BYTE_OFFSET <= right < result):
                raise ValueError("merge IDs must be contiguous and refer only to prior IDs")
            if self.pieces[result - BYTE_OFFSET] != self.pieces[left - BYTE_OFFSET] + self.pieces[right - BYTE_OFFSET]:
                raise ValueError("merge piece bytes do not match merge parents")
            expected += 1
        if expected != self.vocab_size:
            raise ValueError("piece/merge count mismatch")

    @classmethod
    def train(cls, documents: Iterable[bytes], vocab_size: int, *, domain_weights: dict[str, float] | None = None) -> "ByteBPETokenizer":
        """Learn deterministic frequency-weighted BPE merges from byte documents.

        Plain BPE assigns every document the `general` domain. Subclasses may
        override `_training_segments` to supply lossless domain-labelled spans.
        """
        if vocab_size < BYTE_OFFSET + 256:
            raise ValueError("vocabulary must reserve all special and byte IDs")
        sequences: list[tuple[list[int], str]] = []
        for document in documents:
            for segment, domain in cls._training_segments(bytes(document)):
                if segment:
                    sequences.append(([BYTE_OFFSET + value for value in segment], domain))
        weights = {"general": 1.0, **(domain_weights or {})}
        pieces = [bytes((i,)) for i in range(256)]
        merges: list[tuple[int, int, int]] = []
        while BYTE_OFFSET + len(pieces) < vocab_size:
            counts: Counter[tuple[int, int]] = Counter()
            for sequence, domain in sequences:
                weight = weights.get(domain, 1.0)
                for pair in zip(sequence, sequence[1:]):
                    counts[pair] += weight
            if not counts:
                break
            # Stable tie-breaks make byte-identical training inputs reproducible.
            pair = min(counts, key=lambda item: (-counts[item], pieces[item[0] - BYTE_OFFSET] + pieces[item[1] - BYTE_OFFSET], item))
            result = BYTE_OFFSET + len(pieces)
            pieces.append(pieces[pair[0] - BYTE_OFFSET] + pieces[pair[1] - BYTE_OFFSET])
            merges.append((pair[0], pair[1], result))
            sequences = [(cls._replace_pair(sequence, pair, result), domain) for sequence, domain in sequences]
        return cls(pieces, merges)

    @staticmethod
    def _training_segments(document: bytes) -> list[tuple[bytes, str]]:
        return [(document, "general")]

    @staticmethod
    def _replace_pair(sequence: list[int], pair: tuple[int, int], replacement: int) -> list[int]:
        output: list[int] = []
        index = 0
        while index < len(sequence):
            if index + 1 < len(sequence) and (sequence[index], sequence[index + 1]) == pair:
                output.append(replacement); index += 2
            else:
                output.append(sequence[index]); index += 1
        return output

    def _encode_segment(self, data: bytes, start: int) -> Encoding:
        units = [(BYTE_OFFSET + byte, start + index, start + index + 1) for index, byte in enumerate(data)]
        for left, right, result in self.merges:
            merged: list[tuple[int, int, int]] = []
            index = 0
            while index < len(units):
                if index + 1 < len(units) and units[index][0] == left and units[index + 1][0] == right:
                    merged.append((result, units[index][1], units[index + 1][2])); index += 2
                else:
                    merged.append(units[index]); index += 1
            units = merged
        return Encoding([unit[0] for unit in units], [(unit[1], unit[2]) for unit in units])

    def _segments_for_encode(self, data: bytes) -> list[tuple[bytes, int]]:
        return [(data, 0)]

    def encode_bytes(self, data: bytes) -> Encoding:
        ids: list[int] = []; offsets: list[tuple[int, int]] = []
        for segment, start in self._segments_for_encode(bytes(data)):
            encoded = self._encode_segment(segment, start)
            ids.extend(encoded.ids); offsets.extend(encoded.offsets)
        return Encoding(ids, offsets)

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False, allowed_special: Iterable[str] = ()) -> Encoding:
        allowed = set(allowed_special)
        unknown = allowed - set(SPECIAL_TOKENS)
        if unknown:
            raise ValueError(f"unknown special tokens requested: {sorted(unknown)}")
        # Ordinary text never gains control IDs solely because it resembles one.
        chunks: list[tuple[str, int | None]] = []
        cursor = 0
        while allowed:
            matches = [(text.find(token, cursor), token) for token in allowed if text.find(token, cursor) >= 0]
            if not matches:
                break
            position, token = min(matches, key=lambda item: (item[0], -len(item[1]), item[1]))
            chunks.append((text[cursor:position], None)); chunks.append((token, SPECIAL_TOKENS[token])); cursor = position + len(token)
        chunks.append((text[cursor:], None))
        ids = [SPECIAL_TOKENS["<|bos|>"]] if add_bos else []
        offsets = [(-1, -1)] if add_bos else []
        byte_cursor = 0
        for chunk, special_id in chunks:
            if special_id is None:
                data = chunk.encode("utf-8")
                encoded = self.encode_bytes(data)
                ids.extend(encoded.ids); offsets.extend([(start + byte_cursor, end + byte_cursor) for start, end in encoded.offsets]); byte_cursor += len(data)
            else:
                ids.append(special_id); offsets.append((-1, -1)); byte_cursor += len(chunk.encode("utf-8"))
        if add_eos:
            ids.append(SPECIAL_TOKENS["<|eos|>"]); offsets.append((-1, -1))
        return Encoding(ids, offsets)

    def encode_batch(self, texts: Iterable[str], **kwargs: object) -> list[Encoding]:
        return [self.encode(text, **kwargs) for text in texts]

    def encode_stream(self, documents: Iterable[str], **kwargs: object) -> Iterable[Encoding]:
        """Memory-bounded document stream; each yielded document is independent."""
        for document in documents:
            yield self.encode(document, **kwargs)

    def decode_bytes(self, ids: Iterable[int], *, skip_special_tokens: bool = True) -> bytes:
        output = bytearray()
        for token_id in ids:
            if token_id in SPECIAL_TOKENS.values():
                if not skip_special_tokens:
                    raise ValueError("control IDs have no byte surface; choose skip_special_tokens=True")
                continue
            index = int(token_id) - BYTE_OFFSET
            if not 0 <= index < len(self.pieces):
                raise ValueError(f"invalid token ID: {token_id}")
            output.extend(self.pieces[index])
        return bytes(output)

    def decode(self, ids: Iterable[int], *, errors: str = "strict", skip_special_tokens: bool = True) -> str:
        return self.decode_bytes(ids, skip_special_tokens=skip_special_tokens).decode("utf-8", errors=errors)

    def decode_batch(self, batches: Iterable[Iterable[int]], **kwargs: object) -> list[str]:
        return [self.decode(ids, **kwargs) for ids in batches]

    def inspect_vocabulary(self) -> list[dict]:
        rows = [{"id": token_id, "kind": "special", "name": name} for name, token_id in SPECIAL_TOKENS.items()]
        for index, piece in enumerate(self.pieces):
            token_id = BYTE_OFFSET + index
            rows.append({"id": token_id, "kind": "byte" if index < 256 else "subword", "byte_length": len(piece), "base64": _b64(piece)})
        return rows

    def to_dict(self) -> dict:
        return {"format": "mink_tokenizer", "version": SERIALIZATION_VERSION, "algorithm": self.algorithm,
                "special_tokens": SPECIAL_TOKENS, "byte_offset": BYTE_OFFSET,
                "pieces_base64": [_b64(piece) for piece in self.pieces], "merges": [list(merge) for merge in self.merges]}

    def tokenizer_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def save(self, path: str | Path) -> None:
        target = Path(path); target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), sort_keys=True, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, payload: dict) -> "ByteBPETokenizer":
        if payload.get("format") != "mink_tokenizer" or payload.get("version") != SERIALIZATION_VERSION:
            raise ValueError("unsupported MINK tokenizer serialization")
        if payload.get("algorithm") != cls.algorithm:
            raise ValueError("serialized algorithm does not match requested tokenizer class")
        if payload.get("special_tokens") != SPECIAL_TOKENS or payload.get("byte_offset") != BYTE_OFFSET:
            raise ValueError("unsupported special-token or byte-ID contract")
        return cls([_unb64(piece) for piece in payload["pieces_base64"]], [tuple(merge) for merge in payload["merges"]])
