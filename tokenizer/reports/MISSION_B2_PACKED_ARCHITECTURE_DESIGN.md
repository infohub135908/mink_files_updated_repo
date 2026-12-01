# Mission B.2 — Packed Architecture Design

## Memory layout

Per document/segment:
- `values: array('i')` — token IDs (4 bytes each)
- `prev: array('i')` — previous live position (-1 sentinel)
- `nxt: array('i')` — next live position (-1 sentinel)
- `alive: bytearray` — live/dead flag (1 byte each)

Per pair:
- `occurrences: dict[pair, list[int]]` — flat position ids (doc*SCALE+pos), no tuple objects
- `counts: dict[pair, Fraction]` — exact counts
- `heap: list[pair]` + `heap_pos: dict[pair, int]` — one entry per distinct pair (indexed heap)

## Per-position size: 4+4+4+1 = 13 bytes (vs ~112 bytes in the original Python list design).

## Heap: bounded by distinct pairs, not positions.

## Merge update: O(log P) per edge change via sift up/down.

## Occurrence removal: stale entries left in lists; merge application checks alive[]. Lists are rebuilt (popped) after each merge for the merged pair.

## Integer widths: 32-bit positions (SCALE=2^24 supports 16M positions per doc). Overflow: checked by Python (arbitrary precision); native port would need checked casts.

## Worst-case time: O(N log M) per Zouhar et al., with per-merge occurrence scan.

## Memory complexity: O(N) positions + O(P) pairs/heap, with small constant.

## Measured result: 8-12x reduction in peak memory (see BPE_PACKED_COMPARE.csv).
"""