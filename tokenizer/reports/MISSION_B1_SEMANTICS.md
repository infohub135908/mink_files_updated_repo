# Mission B.1 — Frozen Byte-BPE Training Semantics

## 1. Input semantics

- A training corpus is an **ordered, re-iterable sequence of byte documents**.
- Documents are the atomic training units. Pairs never cross document boundaries.
- Empty documents contribute no pairs and no bytes (but are counted in document totals).
- One-byte documents contribute no pairs.
- Duplicate documents are counted independently (each occurrence contributes its full weight).
- Document order does **not** affect the final merge sequence: pair counts are summed over all documents, and tie-breaking uses merged byte sequence then pair IDs, not document order. (Verified empirically; see correctness report.)
- Raw bytes enter the initial vocabulary as IDs 3..258 (BYTE_OFFSET=3, 256 entries). Special tokens PAD/BOS/EOS occupy 0/1/2.
- No pre-tokenization is applied. The whole document is one training segment (domain "general") unless a subclass overrides `_training_segments`.

## 2. Pair-counting semantics

- Every overlapping adjacent pair within a document/segment is counted once per occurrence.
- Counts are weighted by the document's domain weight (default 1.0 for "general").
- After a merge, counts are updated only around replacement boundaries (incremental) or recomputed (reference); both produce identical results.
- Self-overlapping pairs (e.g. (A,A) in "AAA") are handled left-to-right: "AAA" with pair (A,A) yields one merge at positions (0,1), leaving position 2.
- Document boundaries are preserved: the last byte of document i and first byte of document i+1 never form a pair.

## 3. Merge-selection semantics

- Select the pair with the highest total weighted count.
- Minimum count: any count > 0 (i.e., at least one occurrence).
- Tie-breaking: among equal counts, choose the pair whose merged byte sequence is lexicographically smallest; then by pair (left_id, right_id) ascending. Implemented via a binary heap keyed on `(-count, merged_bytes, pair)` (lazy stale-entry skipping). The reference trainer uses `min(counts, key=...)` over the count dict; both produce identical selection.
- Stale heap entries (lazy heap) are skipped when their recorded count or merged bytes no longer match.
- If no valid pair remains (counts empty), training stops early (achieved vocab < requested).
- If the target vocabulary exceeds available distinct merges, the trainer raises/records exhaustion rather than inventing merges. `train_byte_bpe` raises `TrainingError` if `tokenizer.vocab_size != config.vocab_size`.

## 4. Vocabulary semantics

- Initial: 256 byte pieces (IDs 3..258) plus 3 special tokens = 259.
- Each merge creates one new piece: `pieces[left] + pieces[right]`, assigned the next contiguous ID.
- Merge record: `(left_id, right_id, result_id)`.
- No duplicate byte strings enter the vocabulary (each merge produces a distinct new string by construction; the reference validates contiguity).
- Requested vocab_size must be >= 259 (BYTE_OFFSET + 256). Values below raise.

## 5. Determinism

- Same logical corpus + same config => identical merge list and tokenizer hash across fresh processes and hash seeds (verified in tests).
- No use of set/dict iteration order in merge selection (sorted occurrence lists; min over counts dict is order-independent by key).

## 6. Domain weights

- `domain_weights: dict[str, float]` maps domain name -> weight. Default "general" = 1.0.
- Weights are applied as multipliers to pair counts.
- Float weights are converted to exact rationals internally in the compact/weighted trainers; the reference uses floats. For the tested weights (1.0, 2.0, 0.8, 1.2, 1.8, 2.2) results match exactly.

## 7. Known ambiguities / decisions

- The reference trainer recomputes all counts from scratch each merge (O(N * merges)); the incremental trainer updates locally. Both agree.
- Weighted unique-unit deduplication is mathematically equivalent only when documents are independent training units (pairs don't cross boundaries) — true here.
- Pre-tokenization is NOT part of the current objective. Introducing it would be a versioned policy change.
- `DirectoryCorpus.chunk_bytes` splits files into documents; this DOES change the objective (pairs cannot cross chunk boundaries). Flagged as a boundary issue (see B.1.4). The default (chunk_bytes=None) treats each file as one document.
"""