# Failure analysis

- CPR v0.2 failed delayed copy and is rejected as a scaling candidate.
- The sequential delta reference is orders slower than attention on this CPU; this exposes reference implementation overhead, not GPU kernel performance.
- At 300 steps, all new models were chance on copy. Training duration strongly changes conclusions, so fixed-token curves are mandatory.
- Hybrid copy is weaker/slower than Transformer in the one 1,000-step comparison; it has only one seed.
- Both models fail associative retrieval after 1,000 steps. The task may need hyperparameter work, but current evidence does not meet acceptance criteria.
- Full attention's quadratic prefill/cache remains a real long-context cost; GQA and FlashAttention mitigate different parts of it but do not erase it.
- Delta memory can overwrite/compress information and depends on custom scan kernels for GPU efficiency.

Therefore neither CPR nor HGD is ready for a 300M run. The Transformer is the practical baseline, pending AMD pilot measurements and corpus readiness.
