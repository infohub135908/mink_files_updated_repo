"""Compact and weighted byte-BPE training variants.

These implement the SAME training objective as ``bpe_train_fast.IncrementalBPETrainer``
and ``bpe.ByteBPETokenizer.train``: frequency-weighted BPE with deterministic
tie-breaking by merged byte sequence then pair IDs, left-to-right merge
application, and whole-document boundaries.

Variants:

* ``CompactIncrementalBPETrainer`` (Architecture B): identical algorithm, but
  stores per-position state in compact ``array('i')`` / ``bytearray`` buffers
  instead of Python lists of Python ints/bools.  Merge logic is unchanged, so
  merge sequences are byte-identical to the reference.

* ``WeightedUnitBPETrainer`` (Architecture F): deduplicates identical training
  segments and applies an integer weight per unique unit.  Pair counts and merge
  choices are scaled by the exact integer weight, so the resulting merge
  sequence is identical to training on the expanded corpus.  This is the
  memory-reduction path for repetitive corpora.

Both trainers use integer pair counts.  Domain weights are accepted as numbers;
non-integral weights are converted to an exact rational (numerator/denominator)
internally so counts stay exact.  For the common uniform case (all weights 1)
counts are plain integers.

No floating-point value is ever used in a merge decision.
"""
from __future__ import annotations

import heapq
import math
from array import array
from collections import defaultdict, Counter
from fractions import Fraction
from typing import Iterable, Sequence

from .bpe import BYTE_OFFSET, ByteBPETokenizer


def _as_weight(value) -> Fraction:
    if isinstance(value, bool):
        raise ValueError("domain weight must not be bool")
    if isinstance(value, int):
        return Fraction(value, 1)
    if isinstance(value, float):
        # Convert via Fraction's exact binary representation, then keep it exact.
        return Fraction(value).limit_denominator(10**9)
    # Allow Fraction or any rational with numerator/denominator.
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        return Fraction(value.numerator, value.denominator)
    raise ValueError(f"unsupported domain weight type: {type(value)!r}")


class CompactIncrementalBPETrainer:
    """Architecture B: compact storage, identical merge semantics."""

    def __init__(self, owner: type[ByteBPETokenizer], documents: Iterable[bytes],
                 domain_weights: dict[str, float] | None = None):
        self.owner = owner
        self._weights_raw = {"general": 1.0, **(domain_weights or {})}
        self._weights = {k: _as_weight(v) for k, v in self._weights_raw.items()}

        # Per-document compact storage.
        self.values: list[array] = []   # array('i') of token ids
        self.prev: list[array] = []     # array('i')
        self.nxt: list[array] = []      # array('i'), -1 terminator
        self.alive: list[bytearray] = []
        self.doc_weights: list[Fraction] = []

        for document in documents:
            for segment, domain in owner._training_segments(bytes(document)):
                if not segment:
                    continue
                sequence = [BYTE_OFFSET + v for v in segment]
                size = len(sequence)
                self.values.append(array("i", sequence))
                self.prev.append(array("i", [i - 1 for i in range(size)]))
                self.nxt.append(array("i", [i + 1 if i + 1 < size else -1 for i in range(size)]))
                self.alive.append(bytearray([1] * size))
                self.doc_weights.append(self._weights.get(domain, Fraction(1, 1)))

        self.counts: dict[tuple[int, int], Fraction] = defaultdict(lambda: Fraction(0, 1))
        self.occurrences: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
        self.heap: list[tuple] = []

    def _weight(self, document: int) -> Fraction:
        return self.doc_weights[document]

    def _add_edge(self, document: int, left: int, pieces: list[bytes]) -> None:
        right = self.nxt[document][left]
        if left < 0 or right < 0:
            return
        pair = (self.values[document][left], self.values[document][right])
        self.counts[pair] += self.doc_weights[document]
        self.occurrences[pair].add((document, left))
        self._offer(pair, pieces)

    def _remove_edge(self, document: int, left: int, pieces: list[bytes] | None = None) -> None:
        if left < 0:
            return
        right = self.nxt[document][left]
        if right < 0:
            return
        pair = (self.values[document][left], self.values[document][right])
        self.counts[pair] -= self.doc_weights[document]
        self.occurrences[pair].discard((document, left))
        if self.counts[pair] <= 0:
            self.counts.pop(pair, None)
            self.occurrences.pop(pair, None)
        else:
            if pieces is not None:
                self._offer(pair, pieces)

    def _offer(self, pair: tuple[int, int], pieces: list[bytes]) -> None:
        count = self.counts.get(pair)
        if count is not None and count > 0:
            # store negative as a comparable key; use Fraction negation
            heapq.heappush(self.heap, (-count, pieces[pair[0] - BYTE_OFFSET] + pieces[pair[1] - BYTE_OFFSET], pair))

    def _best(self, pieces: list[bytes]) -> tuple[int, int] | None:
        while self.heap:
            neg, merged, pair = heapq.heappop(self.heap)
            count = self.counts.get(pair)
            if count is None or count <= 0:
                continue
            if -neg != count:
                continue
            if merged != pieces[pair[0] - BYTE_OFFSET] + pieces[pair[1] - BYTE_OFFSET]:
                continue
            return pair
        return None

    def _initialize(self, pieces: list[bytes]) -> None:
        for document in range(len(self.values)):
            seq = self.values[document]
            for left in range(len(seq) - 1):
                self._add_edge(document, left, pieces)

    def _merge_pair(self, pair: tuple[int, int], result: int, pieces: list[bytes]) -> int:
        applied = 0
        occs = sorted(self.occurrences.get(pair, ()), key=lambda item: item)
        for document, left in occs:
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
        return applied

    def train(self, vocab_size: int) -> ByteBPETokenizer:
        if vocab_size < BYTE_OFFSET + 256:
            raise ValueError("vocabulary must reserve all special and byte IDs")
        pieces = [bytes((i,)) for i in range(256)]
        merges: list[tuple[int, int, int]] = []
        self._initialize(pieces)
        while BYTE_OFFSET + len(pieces) < vocab_size:
            pair = self._best(pieces)
            if pair is None:
                break
            result = BYTE_OFFSET + len(pieces)
            merged = pieces[pair[0] - BYTE_OFFSET] + pieces[pair[1] - BYTE_OFFSET]
            pieces.append(merged)
            applied = self._merge_pair(pair, result, pieces)
            if not applied:
                raise RuntimeError("incremental BPE selected a pair with no valid occurrences")
            merges.append((pair[0], pair[1], result))
        return self.owner(pieces, merges)

    def recomputed_counts(self) -> dict[tuple[int, int], Fraction]:
        result: dict[tuple[int, int], Fraction] = defaultdict(lambda: Fraction(0, 1))
        for document in range(len(self.values)):
            seq = self.values[document]
            for left in range(len(seq)):
                right = self.nxt[document][left]
                if self.alive[document][left] and right >= 0 and self.alive[document][right]:
                    result[(seq[left], seq[right])] += self.doc_weights[document]
        return {k: v for k, v in result.items() if v > 0}


class WeightedUnitBPETrainer:
    """Architecture F: deduplicate identical segments, apply integer weights."""

    def __init__(self, owner: type[ByteBPETokenizer], documents: Iterable[bytes],
                 domain_weights: dict[str, float] | None = None):
        self.owner = owner
        self._weights_raw = {"general": 1.0, **(domain_weights or {})}
        self._weights = {k: _as_weight(v) for k, v in self._weights_raw.items()}

        # Deduplicate (segment, domain) -> total weight.
        unit_weights: dict[tuple[bytes, str], Fraction] = defaultdict(lambda: Fraction(0, 1))
        input_units = 0
        for document in documents:
            for segment, domain in owner._training_segments(bytes(document)):
                if not segment:
                    continue
                unit_weights[(bytes(segment), domain)] += self._weights.get(domain, Fraction(1, 1))
                input_units += 1
        self._input_units = input_units

        # Each unique unit gets weight = sum of its document weights. Store as a
        # single "document" entry with that weight. We keep the same per-position
        # structure as CompactIncrementalBPETrainer but one entry per unique unit.
        self.values: list[array] = []
        self.prev: list[array] = []
        self.nxt: list[array] = []
        self.alive: list[bytearray] = []
        self.doc_weights: list[Fraction] = []

        for (segment, domain), weight in unit_weights.items():
            sequence = [BYTE_OFFSET + v for v in segment]
            size = len(sequence)
            self.values.append(array("i", sequence))
            self.prev.append(array("i", [i - 1 for i in range(size)]))
            self.nxt.append(array("i", [i + 1 if i + 1 < size else -1 for i in range(size)]))
            self.alive.append(bytearray([1] * size))
            self.doc_weights.append(weight)

        self.counts: dict[tuple[int, int], Fraction] = defaultdict(lambda: Fraction(0, 1))
        self.occurrences: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
        self.heap: list[tuple] = []

    # Reuse the same merge machinery by aliasing methods.
    _add_edge = CompactIncrementalBPETrainer._add_edge
    _remove_edge = CompactIncrementalBPETrainer._remove_edge
    _offer = CompactIncrementalBPETrainer._offer
    _best = CompactIncrementalBPETrainer._best
    _initialize = CompactIncrementalBPETrainer._initialize
    _merge_pair = CompactIncrementalBPETrainer._merge_pair
    train = CompactIncrementalBPETrainer.train
    recomputed_counts = CompactIncrementalBPETrainer.recomputed_counts

    @property
    def unique_units(self) -> int:
        return len(self.values)

    @property
    def dedup_ratio(self) -> float:
        unique = len(self.values)
        total = getattr(self, "_input_units", unique)
        if total == 0:
            return 1.0
        return unique / total


def train_compact(owner, documents, vocab_size, *, domain_weights=None):
    return CompactIncrementalBPETrainer(owner, documents, domain_weights).train(vocab_size)


def train_weighted(owner, documents, vocab_size, *, domain_weights=None):
    return WeightedUnitBPETrainer(owner, documents, domain_weights).train(vocab_size)
