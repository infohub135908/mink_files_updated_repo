# BPE trainer optimization

`bpe_train_fast.py` maintains weighted pair counts, occurrence sets, a lazy stale-event heap, and active linked token positions. On each merge it changes only adjacent pair statistics around non-overlapping replacements. Pair selection retains the reference ordering: frequency, merged bytes, then pair IDs.

The fast trainer produced identical pieces, merges, IDs and final tokenization to the reference trainer in the differential test. Its audit mode recomputes active pair counts after every tested merge; counts matched on repeated bytes, overlaps, duplicates and empty documents.

On the first 100,000 bytes of the mixed synthetic corpus at 512 entries, the reference full-recount trainer took 5.9218s; incremental training took 0.7074s: **8.37×**. Incremental peak traced allocations were 49.3MB versus 1.75MB because occurrence indexes trade memory for time. This is a bounded engineering trade-off, not a production-scale proof.
