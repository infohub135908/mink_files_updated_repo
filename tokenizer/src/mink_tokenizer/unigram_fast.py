"""Trie-indexed compatibility path for native byte-Unigram."""
from __future__ import annotations

from .bpe import BYTE_OFFSET
from .unigram import ByteUnigramTokenizer


class _Node:
    __slots__ = ("children", "token_id")
    def __init__(self): self.children: dict[int, _Node] = {}; self.token_id: int | None = None


class FastByteUnigramTokenizer(ByteUnigramTokenizer):
    """Avoid temporary byte slices while retaining score/tie semantics."""
    def __init__(self, pieces=None, scores=None):
        super().__init__(pieces, scores); self._root = _Node()
        for index, piece in enumerate(self.pieces):
            node = self._root
            for byte in piece: node = node.children.setdefault(byte, _Node())
            node.token_id = BYTE_OFFSET + index

    @classmethod
    def from_reference(cls, tokenizer: ByteUnigramTokenizer) -> "FastByteUnigramTokenizer":
        return cls(tokenizer.pieces, tokenizer.scores)

    def _matches(self, data: bytes, position: int):
        node = self._root
        for end in range(position, len(data)):
            node = node.children.get(data[end])
            if node is None: break
            if node.token_id is not None: yield end + 1, node.token_id
