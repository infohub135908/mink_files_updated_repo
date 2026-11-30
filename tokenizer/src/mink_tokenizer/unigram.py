"""Small native byte-fallback Unigram tokenizer with EM score refinement."""
from __future__ import annotations

import math
from collections import Counter
from typing import Iterable

from .bpe import BYTE_OFFSET, ByteBPETokenizer, Encoding


def _logadd(left: float, right: float) -> float:
    if left == -math.inf: return right
    if right == -math.inf: return left
    high, low = (left, right) if left >= right else (right, left)
    return high + math.log1p(math.exp(low - high))


class ByteUnigramTokenizer(ByteBPETokenizer):
    """Viterbi segmentation over learned byte pieces, with byte fallback."""

    algorithm = "mink_byte_unigram"

    def _validate(self) -> None:
        """Unigram pieces are independent candidates, not BPE merge products."""
        if len(self.pieces) < 256 or any(self.pieces[index] != bytes((index,)) for index in range(256)):
            raise ValueError("the first 256 unigram slots must be the canonical byte alphabet")

    def __init__(self, pieces=None, scores=None):
        super().__init__(pieces=pieces, merges=())
        self.scores = list(scores) if scores is not None else [math.log(1 / 256)] * len(self.pieces)
        if len(self.scores) != len(self.pieces): raise ValueError("unigram scores/pieces mismatch")
        self._piece_to_id = {piece: BYTE_OFFSET + index for index, piece in enumerate(self.pieces)}
        self._max_length = max(map(len, self.pieces))

    @classmethod
    def train(cls, documents: Iterable[bytes], vocab_size: int, *, max_piece_length: int = 8, em_iterations: int = 3) -> "ByteUnigramTokenizer":
        if vocab_size < BYTE_OFFSET + 256: raise ValueError("vocabulary must reserve byte fallback")
        corpus = [bytes(document) for document in documents if document]
        candidates: Counter[bytes] = Counter()
        for document in corpus:
            for length in range(2, max_piece_length + 1):
                candidates.update(document[index:index + length] for index in range(0, len(document) - length + 1))
        capacity = vocab_size - BYTE_OFFSET - 256
        # Frequency seeds are independent of the BPE candidate and sorted deterministically.
        extra = [piece for piece, _ in sorted(candidates.items(), key=lambda item: (-item[1], -len(item[0]), item[0]))[:capacity]]
        pieces = [bytes((i,)) for i in range(256)] + extra
        raw = [float(candidates.get(piece, 1)) for piece in pieces]
        total = sum(raw); scores = [math.log(value / total) for value in raw]
        tokenizer = cls(pieces, scores)
        for _ in range(em_iterations): tokenizer._em_refine(corpus)
        return tokenizer

    def _matches(self, data: bytes, position: int):
        for end in range(position + 1, min(len(data), position + self._max_length) + 1):
            token_id = self._piece_to_id.get(data[position:end])
            if token_id is not None: yield end, token_id

    def _em_refine(self, corpus: list[bytes]) -> None:
        expected = [1e-8] * len(self.pieces)
        for data in corpus:
            size = len(data); forward = [-math.inf] * (size + 1); forward[0] = 0.0
            for index in range(size):
                for end, token_id in self._matches(data, index):
                    forward[end] = _logadd(forward[end], forward[index] + self.scores[token_id - BYTE_OFFSET])
            backward = [-math.inf] * (size + 1); backward[size] = 0.0
            for index in range(size - 1, -1, -1):
                for end, token_id in self._matches(data, index):
                    backward[index] = _logadd(backward[index], self.scores[token_id - BYTE_OFFSET] + backward[end])
            normalizer = forward[size]
            for index in range(size):
                for end, token_id in self._matches(data, index):
                    expected[token_id - BYTE_OFFSET] += math.exp(forward[index] + self.scores[token_id - BYTE_OFFSET] + backward[end] - normalizer)
        total = sum(expected); self.scores = [math.log(value / total) for value in expected]

    def _encode_segment(self, data: bytes, start: int) -> Encoding:
        size = len(data); score = [-math.inf] * (size + 1); path: list[tuple[int, int] | None] = [None] * (size + 1); score[0] = 0.0
        for index in range(size):
            for end, token_id in self._matches(data, index):
                candidate = score[index] + self.scores[token_id - BYTE_OFFSET]
                if candidate > score[end] or (candidate == score[end] and (path[end] is None or token_id < path[end][1])):
                    score[end] = candidate; path[end] = (index, token_id)
        ids: list[int] = []; offsets: list[tuple[int, int]] = []; cursor = size
        while cursor:
            previous, token_id = path[cursor] or (cursor - 1, BYTE_OFFSET + data[cursor - 1])
            ids.append(token_id); offsets.append((start + previous, start + cursor)); cursor = previous
        ids.reverse(); offsets.reverse(); return Encoding(ids, offsets)

    def to_dict(self) -> dict:
        payload = super().to_dict(); payload["algorithm"] = self.algorithm; payload["scores"] = self.scores; return payload

    @classmethod
    def from_dict(cls, payload: dict) -> "ByteUnigramTokenizer":
        from .bpe import _unb64, BYTE_OFFSET, SERIALIZATION_VERSION, SPECIAL_TOKENS
        if payload.get("format") != "mink_tokenizer" or payload.get("version") != SERIALIZATION_VERSION or payload.get("algorithm") != cls.algorithm:
            raise ValueError("unsupported unigram serialization")
        if payload.get("special_tokens") != SPECIAL_TOKENS or payload.get("byte_offset") != BYTE_OFFSET or payload.get("merges"):
            raise ValueError("invalid unigram byte/special contract")
        return cls([_unb64(piece) for piece in payload["pieces_base64"]], payload["scores"])
