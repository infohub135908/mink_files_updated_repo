# Experimental results

## Scope

These are CPU-only reference experiments, not a performance prediction for an AMD MI300X. CPR uses 40,576 parameters for three hierarchy levels; the Transformer baseline uses 36,000. Both use vocabulary 64, width 32, batch 16, and float32. Source CSVs preserve raw rows; some console-interrupted runs can create duplicate rows, so the tables below name the selected configurations exactly.

## Functional tests

`python test_causality.py` passed every tested combination:

- lengths 16, 32, 64, 128;
- levels 2, 3, 4;
- all boundaries `t` in each sequence;
- shape checks, finite logits, finite gradients, and completion-index checks.

Changing all tokens strictly after `t` did not change logits through `t`. This establishes causality for this reference, not for any fused or future implementation.

## Synthetic training after 100 steps, seed 0

| Task, length 32 | CPR validation CE | CPR exact | Transformer validation CE | Transformer exact |
|---|---:|---:|---:|---:|
| Local cyclic next token | 0.0350 | 0.9919 | 0.0117 | 1.0000 |
| Period-4 pattern | 4.1573 | 0.0224 | 3.8060 | 0.0910 |
| Delayed random copy | 4.1392 | 0.0156 | 4.1252 | 0.0186 |
| Key/value associative final answer | 3.7385 | 0.0000 | 3.4620 | 0.0156 |

Both tiny models learn the trivial local task. One hundred steps is intentionally too short to judge the other tasks; it is reported because it was executed, not because it supports a capability claim.

## Delayed-copy gate: 1,000 steps, sequence length 32

The delayed-copy task presents 16 random identifiers followed by an exact copy. Exact score measures all copied tokens; chance is about `1/64 = 1.56%`.

| Seed | CPR exact | CPR CE | CPR tok/s | Transformer exact | Transformer CE | Transformer tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.0139 | 4.1181 | 23,702.6 | 1.0000 | 1.9944 | 43,336.7 |
| 3 | 0.0156 | 4.1096 | 26,685.7 | 0.9995 | 1.9923 | 46,406.1 |

This is a reproducible failure of **this faithful-low-rank reference configuration** on a basic exact-copy gate. The logged detail and update norms were nonzero, so the run did not simply set every update parameter to zero. They do not show that the streams carry useful retrieval information.

## Exact code-like payload retrieval

After 1,000 delayed-copy training steps at length 32, the CPR retrieval run obtained **0.0 exact accuracy for every recorded category** (random identifiers, paths, numerical strings, function names, code fragments, repeated symbols, and key/value strings) at distances 8, 16, 32, and 64. The result file is `retrieval_cpr.csv`.

The Transformer learned almost-perfect copy at its trained distance 16 (0.9961–1.0000 over those categories), but it failed to extrapolate well to lengths 16, 64, or 128 because it was trained only at length 32 with learned absolute positions. This is a limitation of the baseline and test protocol, not evidence of length generalization.

## Ablation, delayed copy, 100 steps, seed 7

| Variant | Validation CE | Exact copy |
|---|---:|---:|
| Full | 4.1343 | 0.0166 |
| No detail read | 4.1327 | 0.0166 |
| No coarse update | 4.1384 | 0.0166 |
| No top-down synthesis | 4.1318 | 0.0166 |
| Input-independent random detail | 4.1365 | 0.0166 |

This short-run ablation finds no measurable detail-stream contribution, but all variants are at chance. It is therefore evidence of no early benefit, not proof that details are intrinsically inert.

## CPU performance

`benchmark_results.csv` records 30 forward/backward steps per point, single thread, batch 16.

| Length | CPR training tok/s | Transformer training tok/s |
|---:|---:|---:|
| 16 | 15,440.7 | 46,591.9 |
| 32 | 25,777.9 | 67,122.8 |
| 64 | 41,400.1 | 74,146.3 |
| 128 | 59,223.8 | 68,650.3 |

CPR's throughput rises with length because fixed Python/kernel overhead is amortized; this is consistent with its fixed-level linear temporal work. It remains slower than this small PyTorch Transformer over the tested range. `rss_delta_bytes` in the CSV is only process-RSS growth across a benchmark run and is **not** a trustworthy peak activation-memory measure.

## Interpretation

The experiments support three narrow conclusions: the reference is causal and numerically trainable; it learns a local task; and it fails the pre-registered delayed-copy gate at this scale while a close-count Transformer succeeds. They do not prove that every possible CPR design fails, nor do they measure MI300X throughput or language-model quality.
