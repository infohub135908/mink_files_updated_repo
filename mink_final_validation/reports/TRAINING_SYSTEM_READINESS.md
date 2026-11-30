# Training-system readiness

## Status: BLOCKED

The project has a correctable control model and synthetic evaluator but lacks the tokenizer and corpus needed for real random-initialization language-model training.

Before a pilot, implement and test a streaming loader with deterministic ordering/shuffle, source provenance, document boundaries/EOS, packing with no cross-document loss leakage, malformed-record handling, and saved loader position. Add explicit configuration for random initialization, optimizer, weight decay, LR/warmup schedule, clipping, accumulation, BF16, validation, checkpoint hashes, RNG state, and resume recovery. Each new choice must be marked proposed until it has an executable test.
