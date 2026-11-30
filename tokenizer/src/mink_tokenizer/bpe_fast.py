"""Reference-compatible event-driven encoder for native MINK byte BPE."""
from __future__ import annotations

import heapq
from .bpe import BYTE_OFFSET, ByteBPETokenizer, Encoding


class FastByteBPETokenizer(ByteBPETokenizer):
    """Apply only mergeable adjacent pairs, ordered by original merge rank.

    A heap event is `(merge_rank, original_left_position)`.  Arrays model an
    intrusive linked list; stale events are rejected after local neighbourhood
    updates.  This is semantically compatible with reference BPE's ordered,
    non-overlapping whole-sequence merge passes.
    """

    def __init__(self, pieces=None, merges=()):
        super().__init__(pieces=pieces, merges=merges)
        self._rank = {(left, right): rank for rank, (left, right, _) in enumerate(self.merges)}
        self._result = {(left, right): result for left, right, result in self.merges}

    @classmethod
    def from_reference(cls, tokenizer: ByteBPETokenizer) -> "FastByteBPETokenizer":
        return cls(tokenizer.pieces, tokenizer.merges)

    def _encode_segment(self, data: bytes, start: int) -> Encoding:
        size = len(data)
        if not size: return Encoding([], [])
        values = [BYTE_OFFSET + value for value in data]
        begins = [start + index for index in range(size)]
        ends = [start + index + 1 for index in range(size)]
        previous = [index - 1 for index in range(size)]
        following = [index + 1 if index + 1 < size else -1 for index in range(size)]
        alive = [True] * size
        events: list[tuple[int, int]] = []

        def offer(left: int) -> None:
            right = following[left] if left >= 0 else -1
            if right >= 0:
                rank = self._rank.get((values[left], values[right]))
                if rank is not None: heapq.heappush(events, (rank, left))

        for index in range(size - 1): offer(index)
        while events:
            rank, left = heapq.heappop(events); right = following[left]
            if not alive[left] or right < 0 or not alive[right]: continue
            pair = (values[left], values[right])
            if self._rank.get(pair) != rank: continue
            result = self._result[pair]
            successor = following[right]
            values[left] = result; ends[left] = ends[right]
            following[left] = successor; alive[right] = False
            if successor >= 0: previous[successor] = left
            offer(previous[left]); offer(left)
        ids: list[int] = []; offsets: list[tuple[int, int]] = []
        index = 0
        while index >= 0:
            if alive[index]: ids.append(values[index]); offsets.append((begins[index], ends[index]))
            index = following[index]
        return Encoding(ids, offsets)
