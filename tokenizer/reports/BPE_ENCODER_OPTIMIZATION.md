# BPE encoder optimization

`bpe_fast.py` preserves `bpe.py` as the immutable reference and uses a merge-rank heap plus array-backed linked positions. Each event is validated for staleness; only the two local adjacency edges affected by a merge are offered again. Heap order is `(rank, original-left-position)`, which matches reference BPE's merge order and left-to-right non-overlap behavior.

Differential testing passed 1,005 deterministic byte cases, including random bytes, repeated patterns, overlaps, boundaries, invalid UTF-8, and long sequences. For every case IDs, byte offsets and decoded bytes match the reference.

On the 102,400-byte mixed workload, reference BPE encoded at 41,073 B/s and fast BPE at 620,505 B/s: **15.11×**. Across additional repetitive and diverse workloads, measured speedups were 16.11× and 21.47×. Fast BPE has higher peak Python allocation (21.7MB versus 15.7MB on the mixed case) because it stores heap events and linked arrays; it remains bounded and far below the 2GB limit.
