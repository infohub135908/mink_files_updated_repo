"""Incremental, reference-compatible native byte-BPE training."""
from __future__ import annotations

import heapq
from collections import defaultdict
from typing import Iterable

from .bpe import BYTE_OFFSET, ByteBPETokenizer


class IncrementalBPETrainer:
    """Maintain adjacent-pair counts and occurrence indexes through merges.

    Counts/occurrences are updated only around replacement boundaries.  The
    chosen pair uses the same frequency, merged-bytes, and pair-ID ordering as
    `ByteBPETokenizer.train`, producing identical vocabularies for a fixed
    corpus and domain weights.
    """

    def __init__(self, owner: type[ByteBPETokenizer], documents: Iterable[bytes], domain_weights: dict[str, float] | None):
        self.owner = owner; self.weights = {"general": 1.0, **(domain_weights or {})}
        self.values: list[list[int]] = []; self.prev: list[list[int]] = []; self.next: list[list[int]] = []; self.alive: list[list[bool]] = []; self.doc_weights: list[float] = []
        for document in documents:
            for segment, domain in owner._training_segments(bytes(document)):
                if not segment: continue
                sequence = [BYTE_OFFSET + value for value in segment]; size = len(sequence)
                self.values.append(sequence); self.prev.append([index - 1 for index in range(size)]); self.next.append([index + 1 if index + 1 < size else -1 for index in range(size)]); self.alive.append([True] * size); self.doc_weights.append(self.weights.get(domain, 1.0))
        self.counts: dict[tuple[int, int], float] = defaultdict(float)
        self.occurrences: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
        self.heap: list[tuple[float, bytes, tuple[int, int]]] = []

    def _add_edge(self, document: int, left: int, pieces: list[bytes]) -> None:
        right = self.next[document][left]
        if left < 0 or right < 0: return
        pair = (self.values[document][left], self.values[document][right]); self.counts[pair] += self.doc_weights[document]; self.occurrences[pair].add((document, left)); self._offer(pair, pieces)

    def _remove_edge(self, document: int, left: int, pieces: list[bytes] | None = None) -> None:
        if left < 0: return
        right = self.next[document][left]
        if right < 0: return
        pair = (self.values[document][left], self.values[document][right]); self.counts[pair] -= self.doc_weights[document]; self.occurrences[pair].discard((document, left))
        if self.counts[pair] <= 0: self.counts.pop(pair, None); self.occurrences.pop(pair, None)
        else:
            # Re-offer the new count so the lazy heap contains an entry at the
            # current frequency.  Counts may change by more than one (weighted
            # corpora), so the previous push alone is not sufficient.
            if pieces is not None: self._offer(pair, pieces)

    def _offer(self, pair: tuple[int, int], pieces: list[bytes]) -> None:
        count = self.counts.get(pair, 0.0)
        if count > 0: heapq.heappush(self.heap, (-count, pieces[pair[0] - BYTE_OFFSET] + pieces[pair[1] - BYTE_OFFSET], pair))

    def _best(self, pieces: list[bytes]) -> tuple[int, int] | None:
        while self.heap:
            negative, merged, pair = heapq.heappop(self.heap); count = self.counts.get(pair, 0.0)
            if count <= 0 or -negative != count or merged != pieces[pair[0] - BYTE_OFFSET] + pieces[pair[1] - BYTE_OFFSET]: continue
            # A newer equal-count candidate might share the heap; heap ordering
            # itself reproduces reference tie breaks by merged bytes then IDs.
            return pair
        return None

    def _initialize(self, pieces: list[bytes]) -> None:
        for document, sequence in enumerate(self.values):
            for left in range(len(sequence) - 1): self._add_edge(document, left, pieces)

    def recomputed_counts(self) -> dict[tuple[int, int], float]:
        """Slow audit helper: derive active-pair counts without occurrence data."""
        result: dict[tuple[int, int], float] = defaultdict(float)
        for document, sequence in enumerate(self.values):
            for left in range(len(sequence)):
                right = self.next[document][left]
                if self.alive[document][left] and right >= 0 and self.alive[document][right]:
                    result[(self.values[document][left], self.values[document][right])] += self.doc_weights[document]
        return dict(result)

    def _merge_pair(self, pair: tuple[int, int], result: int, pieces: list[bytes]) -> int:
        applied = 0
        # Reference replacement scans each sequence from left to right.  This
        # ordering is essential for self-overlapping pairs such as (A, A).
        for document, left in sorted(self.occurrences.get(pair, ()), key=lambda item: item):
            right = self.next[document][left]
            if not self.alive[document][left] or right < 0 or not self.alive[document][right] or (self.values[document][left], self.values[document][right]) != pair: continue
            before = self.prev[document][left]; after = self.next[document][right]
            self._remove_edge(document, before, pieces); self._remove_edge(document, left, pieces); self._remove_edge(document, right, pieces)
            self.values[document][left] = result; self.next[document][left] = after; self.alive[document][right] = False
            if after >= 0: self.prev[document][after] = left
            self._add_edge(document, before, pieces); self._add_edge(document, left, pieces); applied += 1
        return applied

    def train(self, vocab_size: int, merge_prefix=None) -> ByteBPETokenizer:
        if merge_prefix:
            raise NotImplementedError("incremental trainer resume not implemented; use packed")
        if vocab_size < BYTE_OFFSET + 256: raise ValueError("vocabulary must reserve all special and byte IDs")
        pieces = [bytes((index,)) for index in range(256)]; merges: list[tuple[int, int, int]] = []; self._initialize(pieces)
        while BYTE_OFFSET + len(pieces) < vocab_size:
            pair = self._best(pieces)
            if pair is None: break
            result = BYTE_OFFSET + len(pieces); merged = pieces[pair[0] - BYTE_OFFSET] + pieces[pair[1] - BYTE_OFFSET]
            pieces.append(merged); applied = self._merge_pair(pair, result, pieces)
            if not applied: raise RuntimeError("incremental BPE selected a pair with no valid occurrences")
            merges.append((pair[0], pair[1], result))
        return self.owner(pieces, merges)


def train_fast(owner: type[ByteBPETokenizer], documents: Iterable[bytes], vocab_size: int, *, domain_weights: dict[str, float] | None = None) -> ByteBPETokenizer:
    return IncrementalBPETrainer(owner, documents, domain_weights).train(vocab_size)
