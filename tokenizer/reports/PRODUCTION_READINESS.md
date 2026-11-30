# Production readiness

## Status: NOT PRODUCTION READY

Gates 1 and 6 are passed for the bounded Python reference: lossless byte reconstruction, deterministic training on identical fixtures, stable IDs, explicit control-token behavior, versioned serialization, reload equivalence, batch/stream equivalence, and automated tests have passed.

Gate 2 is only partially satisfied: MINK-HBT is a genuine routed and weighted hybrid implementation, but its design remains a hypothesis. Gate 3 is not passed because HBT did not surpass native byte-BPE compression on the fixed synthetic suite. Gate 4 is not passed for HBT because it did not improve encoding speed. Gate 5 has analytical parameter evidence. Gate 7 is blocked: no approved MINK corpus is available.

The stored `artifacts/mink_hbt_synthetic_v512.json` is a synthetic-fixture research artifact. It is not a production MINK tokenizer and must not be used to train MINK without a separate corpus, vocabulary-size, and model-integration decision.
