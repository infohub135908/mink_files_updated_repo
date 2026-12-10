# Track A — Task Definitions (Architecture-Core Competition)

**Stage 2 — MINK AI: PRAXIS v2 vs Mamba-2 vs RetNet**

All tasks are deterministic, generated from recorded seeds, and use the same
train/validation/test splits and token budgets for every contestant. This
corrects the Stage 1 testing-level mismatch by comparing architecture cores at
matched parameter budgets (Track A small tier: max pairwise deviation 1.81%).

## Input representation

All tasks present sequences of token IDs to the architecture core as hidden
states. A shared, frozen input embedding maps task token IDs -> hidden vectors
of the matched core dimension. The same embedding matrix is used for all three
contestants at a given tier. A common task readout head (linear, counted
separately from core parameters) maps hidden states -> task output logits.

## Common controls

- Fixed seed set for train/validation/test generation.
- Same raw sequences, tokenization, splits, token budgets for all contestants.
- No test example enters training.
- Results are synthetic sequence-learning measurements, NOT evidence of
  general natural-language intelligence.

## Task suite

### Task A — Basic Copy
The model receives a random token sequence and must reproduce a designated
earlier portion at the end. Measures exact-match accuracy and token accuracy.

### Task B — Delayed Copy
Information is presented, followed by intervening filler tokens, then the model
must reproduce the original information. Delay is varied; test delays exceed
training delays (tests length/delay generalization).

### Task C — Selective Copy
The model must identify designated relevant tokens and ignore distractor tokens.
Distractor count and spacing are varied.

### Task D — Associative Recall
Key-value pairs are presented; later a key is queried; the model must return the
corresponding value. Both familiar and unseen keys are tested.

### Task E — Induction and Repetition
Repeated patterns are presented; the model must predict the continuation.
Tests whether the architecture uses repeated structure.

### Task F — Finite-State Tracking
Parity, state-transition, and controlled sequence-state update tasks. The model
must maintain a hidden state over the sequence.

### Task G — Long-Range Dependency
Critical information is placed near the sequence start and must be used near the
end. Distance is increased systematically.

### Task H — Arithmetic and Modular Reasoning
Deterministic small/modular arithmetic. Answer generators avoid leaking answers.

### Task I — Interference and Robustness
Irrelevant information is added; distractor density and context length are
varied to measure degradation.

### Task J — Length Generalization
Train at shorter lengths, evaluate at substantially longer lengths. Interpolation
is not described as extrapolation.

## Measurement

For each task: exact-match accuracy, token accuracy, loss, and (where relevant)
per-position accuracy. Reported per task, per parameter tier, per seed, with
mean/std across seeds.
