# Controlled V2 versus V3 development validation

## Protocol

Four variants were trained independently from identical frozen-V2 weights: V2, V3 gamma=0, V3 gamma=0.25, and V3 gamma=1. V3 then differs only by its eight gamma scalars (two KRAM blocks times four heads): 45,912 versus 45,904 parameters, a 0.0174% overhead. Three seeds (`101`, `202`, `303`), AdamW (`lr=0.003`, `weight_decay=0.01`), batch 4, and 80 answer-only steps were used for every run. Train and evaluation RNG streams were separate. Graph evaluation used held-out edge parity.

Raw results: `../results/controlled_results.csv`; exact protocol: `../results/protocol.json`.

## Result

This CPU-scaled pilot is **undertrained**. All variants are near chance on long association and cold graph tasks; long association scored 0.0 at every tested distance for every variant. V2 and gamma=0 are effectively identical, as expected. Neither gamma=0.25 nor gamma=1 established a consistent improvement: distractor and three-hop results remain near zero; two-hop means ranged 0.0–0.0208 across variants and therefore cannot support a capability claim.

The appropriate conclusion is not that V3 is worse. It is that this 80-step, vocabulary-320 protocol is unsuitable for selecting a gate design because all models failed to learn the task. Its value is controlled reproducibility, not performance confirmation.

## Gate diagnostics

V3 gates did not saturate in the recorded held-out evaluations (`<0.05` and `>0.95` fractions were zero). Gamma=1 produced mean gates around 0.54–0.62 in displayed long/multihop rows. Raw read RMS was recorded only for V3. Since V2 was not instrumented equivalently and correct retrievals were too rare, there is no valid correct-versus-incorrect energy analysis. In particular, read magnitude must not be treated as confidence from these data.

## Decision

**Modify and re-test**, not retain or reject. The next protocol must first demonstrate learnability on a smaller vocabulary / adequately converged training budget, then repeat the exact V2/V3 comparison with raw-read instrumentation for both variants and report energy-conditioned correctness, gradients, and gate saturation.
