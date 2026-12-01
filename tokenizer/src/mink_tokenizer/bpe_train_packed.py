"""Packed byte-BPE trainer: compact occurrence storage and distinct-pair heap.

Implements the SAME training objective as the reference trainer, but stores
per-position state in typed arrays and maintains per-pair occurrence lists as
flat integer lists (no Python tuple/set objects).  The priority queue holds
one entry per distinct pair (HF style) instead of one per occurrence, so heap
size is bounded by distinct pairs, not corpus size.

Exactness is verified against the reference on the test suite.
"""
from __future__ import annotations

import heapq
from array import array
from collections import defaultdict
from fractions import Fraction
from typing import Iterable, Sequence

from .bpe import BYTE_OFFSET, ByteBPETokenizer
from .bpe_train_compact import _as_weight


class PackedBPETrainer:
    def __init__(self, owner, documents, domain_weights=None):
        self.owner = owner
        self._weights = {"general": _as_weight(1)}
        if domain_weights:
            self._weights.update({k: _as_weight(v) for k, v in domain_weights.items()})

        # Per-document compact storage
        self.values: list[array] = []
        self.prev: list[array] = []
        self.nxt: list[array] = []
        self.alive: list[bytearray] = []
        self.doc_weights: list[Fraction] = []

        for document in documents:
            for segment, domain in owner._training_segments(bytes(document)):
                if not segment:
                    continue
                seq = [BYTE_OFFSET + v for v in segment]
                size = len(seq)
                self.values.append(array("i", seq))
                self.prev.append(array("i", [i - 1 for i in range(size)]))
                self.nxt.append(array("i", [i + 1 if i + 1 < size else -1 for i in range(size)]))
                self.alive.append(bytearray([1] * size))
                self.doc_weights.append(self._weights.get(domain, Fraction(1, 1)))

        # Occurrences: pair -> list of flat position ids (doc * SCALE + pos)
        self.SCALE = 1 << 24  # supports up to 16M positions per doc
        self.occurrences: dict[tuple[int, int], list[int]] = defaultdict(list)
        # Pair counts
        self.counts: dict[tuple[int, int], Fraction] = defaultdict(lambda: Fraction(0, 1))
        # Distinct-pair heap (indexed): heap list of pairs, pos map pair->index
        self.heap: list[tuple[int, int]] = []
        self.heap_pos: dict[tuple[int, int], int] = {}

    def _flat(self, document, pos):
        return document * self.SCALE + pos

    def _unflat(self, fid):
        return fid // self.SCALE, fid % self.SCALE

    def _key(self, pair, pieces):
        count = self.counts.get(pair, Fraction(0, 1))
        return (-count, pieces[pair[0] - BYTE_OFFSET] + pieces[pair[1] - BYTE_OFFSET], pair)

    def _sift_up(self, i, pieces):
        while i > 0:
            p = (i - 1) // 2
            if self._key(self.heap[i], pieces) < self._key(self.heap[p], pieces):
                self.heap[i], self.heap[p] = self.heap[p], self.heap[i]
                self.heap_pos[self.heap[i]] = i
                self.heap_pos[self.heap[p]] = p
                i = p
            else:
                break

    def _sift_down(self, i, pieces):
        n = len(self.heap)
        while True:
            l = 2 * i + 1
            r = 2 * i + 2
            smallest = i
            if l < n and self._key(self.heap[l], pieces) < self._key(self.heap[smallest], pieces):
                smallest = l
            if r < n and self._key(self.heap[r], pieces) < self._key(self.heap[smallest], pieces):
                smallest = r
            if smallest != i:
                self.heap[i], self.heap[smallest] = self.heap[smallest], self.heap[i]
                self.heap_pos[self.heap[i]] = i
                self.heap_pos[self.heap[smallest]] = smallest
                i = smallest
            else:
                break

    def _push_or_update(self, pair, pieces):
        count = self.counts.get(pair, Fraction(0, 1))
        if count <= 0:
            # remove from heap if present
            if pair in self.heap_pos:
                idx = self.heap_pos.pop(pair)
                # mark removed by swapping with last
                if idx < len(self.heap) - 1:
                    last = self.heap.pop()
                    self.heap[idx] = last
                    self.heap_pos[last] = idx
                    self._sift_down(idx, pieces)
                    self._sift_up(idx, pieces)
                else:
                    self.heap.pop()
            return
        if pair in self.heap_pos:
            idx = self.heap_pos[pair]
            self._sift_up(idx, pieces)
            self._sift_down(idx, pieces)
        else:
            self.heap_pos[pair] = len(self.heap)
            self.heap.append(pair)
            self._sift_up(len(self.heap) - 1, pieces)

    def _add_edge(self, document, left, pieces):
        right = self.nxt[document][left]
        if left < 0 or right < 0:
            return
        pair = (self.values[document][left], self.values[document][right])
        self.counts[pair] += self.doc_weights[document]
        self.occurrences[pair].append(self._flat(document, left))
        self._push_or_update(pair, pieces)

    def _remove_edge(self, document, left, pieces):
        if left < 0:
            return
        right = self.nxt[document][left]
        if right < 0:
            return
        pair = (self.values[document][left], self.values[document][right])
        self.counts[pair] -= self.doc_weights[document]
        # occurrence list: leave stale entry; merge application checks alive
        if self.counts[pair] <= 0:
            self.counts.pop(pair, None)
            self.occurrences.pop(pair, None)
        self._push_or_update(pair, pieces)

    def _initialize(self, pieces):
        for document in range(len(self.values)):
            seq = self.values[document]
            for left in range(len(seq) - 1):
                self._add_edge(document, left, pieces)

    def _best(self, pieces):
        while self.heap:
            pair = self.heap[0]
            count = self.counts.get(pair, Fraction(0, 1))
            if count <= 0:
                # remove
                self._push_or_update(pair, pieces)
                continue
            merged = pieces[pair[0] - BYTE_OFFSET] + pieces[pair[1] - BYTE_OFFSET]
            # verify top is still min
            # pop
            self.heap_pos.pop(pair, None)
            if len(self.heap) > 1:
                last = self.heap.pop()
                self.heap[0] = last
                self.heap_pos[last] = 0
                self._sift_down(0, pieces)
            else:
                self.heap.pop()
            return pair
        return None

    def _merge_pair(self, pair, result, pieces):
        applied = 0
        occs = list(self.occurrences.get(pair, ()))
        for fid in occs:
            document, left = self._unflat(fid)
            right = self.nxt[document][left]
            if not self.alive[document][left] or right < 0 or not self.alive[document][right]:
                continue
            if (self.values[document][left], self.values[document][right]) != pair:
                continue
            before = self.prev[document][left]
            after = self.nxt[document][right]
            self._remove_edge(document, before, pieces)
            self._remove_edge(document, left, pieces)
            self._remove_edge(document, right, pieces)
            self.values[document][left] = result
            self.nxt[document][left] = after
            self.alive[document][right] = 0
            if after >= 0:
                self.prev[document][after] = left
            self._add_edge(document, before, pieces)
            self._add_edge(document, left, pieces)
            applied += 1
        # clean occurrence list
        self.occurrences.pop(pair, None)
        return applied

    def train(self, vocab_size, merge_prefix=None):
        if vocab_size < BYTE_OFFSET + 256:
            raise ValueError("vocabulary must reserve all special and byte IDs")
        pieces = [bytes((i,)) for i in range(256)]
        merges = []
        self._initialize(pieces)
        # Replay a saved merge prefix (for checkpoint resume).
        if merge_prefix:
            for (left, right, result) in merge_prefix:
                merged = pieces[left - BYTE_OFFSET] + pieces[right - BYTE_OFFSET]
                pieces.append(merged)
                pair = (left, right)
                applied = self._merge_pair(pair, result, pieces)
                if not applied:
                    raise RuntimeError("packed BPE replay selected a pair with no valid occurrences")
                merges.append((left, right, result))
        while BYTE_OFFSET + len(pieces) < vocab_size:
            pair = self._best(pieces)
            if pair is None:
                break
            result = BYTE_OFFSET + len(pieces)
            merged = pieces[pair[0] - BYTE_OFFSET] + pieces[pair[1] - BYTE_OFFSET]
            pieces.append(merged)
            applied = self._merge_pair(pair, result, pieces)
            if not applied:
                raise RuntimeError("packed BPE selected a pair with no valid occurrences")
            merges.append((pair[0], pair[1], result))
        return self.owner(pieces, merges)

    def recomputed_counts(self):
        result = defaultdict(lambda: Fraction(0, 1))
        for document in range(len(self.values)):
            seq = self.values[document]
            for left in range(len(seq)):
                right = self.nxt[document][left]
                if self.alive[document][left] and right >= 0 and self.alive[document][right]:
                    result[(seq[left], seq[right])] += self.doc_weights[document]
        return {k: v for k, v in result.items() if v > 0}


def train_packed(owner, documents, vocab_size, *, domain_weights=None):
    return PackedBPETrainer(owner, documents, domain_weights).train(vocab_size)
