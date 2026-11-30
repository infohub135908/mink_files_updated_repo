# Training pipeline audit

## Status: PARTIALLY VERIFIED

`src/train_eval.py` is an executable, deterministic synthetic training/evaluation runner for delayed copy, associative retrieval, and byte-copy tasks. It instantiates tiny GQA/MHA-like controls, seeds PyTorch/Python RNGs, uses AdamW, clips gradients, and can append a CSV. It is not a production language-model trainer.

Missing for MINK production training:

- tokenizer loading and tokenizer/model compatibility validation;
- streaming corpus reader, documented records schema, deterministic worker shuffling, and mixture configuration;
- document boundaries, EOS insertion, packing, padding and loss-mask policy;
- train/validation split identity and contamination controls;
- random-initialization training configuration, LR schedule/warmup, BF16 policy, checkpoint/resume/RNG/data-loader state;
- provenance, license, source hashes, and actual token accounting.

No misleading claim of a complete trainer is made. The existing synthetic runner remains useful for CPU correctness only.
