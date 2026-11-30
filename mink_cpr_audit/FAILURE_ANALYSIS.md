# Failure analysis and verdict

## Observed failures

1. **Exact delayed copy failed twice.** The three-block, 40,576-parameter CPR model remained at 1.39% and 1.56% exact retrieval after 1,000 steps (seeds 2 and 3); chance is 1.56%. A 36,000-parameter causal Transformer achieved 100.00% and 99.95% under the same token task and optimizer settings.
2. **All five short-run ablations were indistinguishable at chance.** Removing the detail read, update, or synthesis did not produce a measurable change after 100 copy-task steps. This makes the claimed detail advantage unsupported, not disproven.
3. **The reference was slower on the tested CPU.** Its 16–128 token training throughput was below the Transformer. The timing is dominated by ordinary PyTorch CPU execution and cannot predict ROCm performance.
4. **The reference has no demonstrated associative retrieval.** CPR received 0 exact answers in the short key/value run; the Transformer was only 1.56%, so this experiment is inconclusive except that neither tiny model learned it at 100 steps.

## Failure hypotheses still requiring experiments

- A rank-8 predictor/update may not transmit enough information across pairing boundaries.
- Fixed pairing can cause phase artifacts and cross syntax/identifier boundaries.
- Reading only one completed vector per level can create stale, sparse access to context.
- Top-down `d x d` reads make total computation scale with the number of levels; they may eliminate practical speed gains before fusion.
- The model may need an explicit write gate/decay, stronger predictor, multi-vector reads, learned boundaries, auxiliary objectives, or occasional content-addressed attention.
- The low-rank reference may be a poor choice among the proposal's unspecified variants. This is why the result is not a theorem about all CPR-like models.

## Claims from the adversarial review that were corrected

- The completion-clock derivation is correct.
- The assertion that the coarse vector has capacity exactly `r` is not: `c` remains `d`-dimensional; only an incremental rank-limited route through `U` is established.
- Predictor/detail collapse, inert details, and ungated saturation are empirical hypotheses. The current norm logs disprove neither, but no mathematical argument in the review proves them.
- The review overlooks top-down synthesis work. Weight sharing reduces parameters but does not eliminate `L` reads per token.

## Proposed next decision gate

Do **not** begin a 300M or larger training run from this evidence. If architecture research continues, first change one factor at a time and require it to beat the 36K Transformer on the same copy gate:

1. train a matched CPR grid over rank, predictor width, level count, and pairing phase;
2. add a gated/delta coarse write and compare it to additive update;
3. test multi-vector per-level reads and a content-addressed/hybrid layer;
4. train and evaluate at matched lengths, with three or more seeds, fixed token budget, and a selective-state baseline;
5. profile a correct vectorized implementation on the actual target AMD/ROCm stack before making a throughput claim.

## Final verdict: EXPERIMENTALLY UNSUPPORTED

The proposal is not mathematically invalid: its split/update construction and causality schedule can be implemented coherently. It is functionally valid as a causal network. But the claimed advantages—useful retained detail, exact long-range recall, and competitive efficiency—are unsupported, and the minimal faithful experiment fails a decisive exact-copy gate against a comparable Transformer. It is not justified to scale this baseline to 300M without redesign and a new small-model gate.
