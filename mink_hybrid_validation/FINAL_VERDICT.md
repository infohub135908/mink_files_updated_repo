# Final verdict

## INSUFFICIENT EVIDENCE — CONTINUE VALIDATION.

No hybrid candidate satisfies the predefined promotion criteria. There is no parameter-matched custom hybrid, no official FLA parity run, no KDA/GDN full-training measurement, no common language-model corpus, no 2K/4K/8K AMD measurement, and no MI300X execution.

The only valid local model evidence remains the GQA control: it is causal and learns short delayed copy, but its repaired associative retrieval remains weak. Replacing it with a hybrid would add unverified kernel, parameter-matching, recurrence-state, and retrieval risks without a measured benefit.

**Recommendation: INSUFFICIENT EVIDENCE — CONTINUE VALIDATION.**

Promotion requires all of: pinned upstream FLA commit and Primus environment; KDA/GDN official-reference full/chunkwise output-and-gradient parity; custom-hybrid causality/state-reset/packed-boundary correctness; ≤1% parameter match; three-seed 41M token-matched results; and real MI300X full-step metrics at 2K/4K showing ≥15–20% end-to-end speedup with no meaningful validation/retrieval regression. Only then consider a controlled 300M screening budget.
