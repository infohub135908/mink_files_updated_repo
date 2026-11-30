# Experiment protocol

## Fairness

Match tokenizer, data order, training tokens, context, optimizer family, precision, and parameter convention. Run three seeds for every promoted configuration. Report token-matched, estimated-FLOP-matched, and wall-clock-matched curves separately.

## Required gates

1. Exhaustive future-suffix perturbation at all positions and odd/even lengths.
2. Delayed random copy at distances 8,16,32,64,128,256 and longer if feasible; require ≥95% at trained distances and no unexplained alignment artifact.
3. Randomized code-like identifiers, paths, numbers, hex, fragments, punctuation, commands.
4. Associative key/value retrieval varying distance, records, collisions, distractors, and query placement.
5. Local prediction and induction/generalization at variable sequence lengths.
6. Log loss, exact scores, gradient norm, delta-state/update norms, peak memory, prefill/decode latency, tok/s, and cache growth.

## Promotion rule

HGD advances only if it is non-inferior to the Transformer on all exact retrieval tests and demonstrates a confidence-bounded advantage in one of measured memory, decode latency, throughput, or quality per matched compute. Otherwise retain the Transformer and reject HGD for this scale.
