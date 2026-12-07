# Phase X.1 final architecture recommendation

## Recommendation: modify and re-test

Keep the V3 streaming-state repair: it has a direct causal ownership argument and now passes irregular, singleton, multi-macro-block, reset, and batch-independence tests. Do **not** retain the content-aware gate as a favored architecture change yet. The controlled pilot does not establish it as useful because all compared models were undertrained and failed the headline tasks.

The next experiment should not create another architecture version. First run a converged, one-hop associative calibration at a tractable vocabulary and verify that V2 reaches a predeclared accuracy threshold on three seeds. Freeze that step budget, then repeat V2/gamma-0/gamma-small/gamma-1 with equal inputs and instrument both V2 and V3 raw reads. Only if a gate variant improves held-out retrieval without LM regression should a retention/erase/commitment mechanism be tested independently.

No language-model comparison or detailed CPU component profile is reported because the controlled retrieval pilot failed its learnability gate; inventing apparent precision from an uncalibrated benchmark would not be scientifically valid. GPU work remains blocked by unavailable hardware.
