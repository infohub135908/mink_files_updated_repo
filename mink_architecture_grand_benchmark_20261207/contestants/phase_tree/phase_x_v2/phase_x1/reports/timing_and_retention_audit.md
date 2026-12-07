# KRAM timing and retention audit

The frozen recurrence updates memory before producing the reported read: it computes `S_t` and then emits `q_t^T S_t`. This permits the current position to read its own write. It remains causal for next-token language modeling because the loss at position `t` predicts token `t+1`; however, association benchmarks must score logits at the query-key token, not at the target token. The Phase X generator uses that answer position and the V3 future-perturbation test confirms causality.

Alpha and beta are distinct parameters, but update coupling remains: beta simultaneously scales the key-direction prediction subtraction and the new residual write. Alpha globally retains/decays every memory direction. Thus the implementation has separate global retention and write strength, but not independently controlled selective erase and commitment. No retention variant was introduced in X.1 because the gate pilot did not reach learnability.

The configured V2 Anchor backend is not dispatched inside its implementation: it uses eager einsum/softmax score construction. Consequently, configured backend labels must not be reported as actual SDPA or FlashAttention use until that code path is implemented and tested.
