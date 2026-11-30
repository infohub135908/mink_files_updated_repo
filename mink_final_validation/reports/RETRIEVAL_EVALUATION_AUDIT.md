# Retrieval evaluation audit

## Corrected generator defect

The old `unique_associative` implementation sampled keys from a broad range and values from a shifted broad range; those ranges could overlap. The repaired generator partitions token IDs into explicit, disjoint key/value namespaces. It also excludes active record IDs from filler and records namespace/loss metadata.

`tests/test_retrieval_integrity.py` passed deterministic generation, unique-key validation, last-preceding-write collision semantics, exact query/answer alignment, and a gradient check proving `answer_loss` only supervises answer positions.

## Status of model results

No retrieval training was run in this continuation. The repaired generator does not prove a model can learn retrieval. The earlier ~21.9% small-task result remains a warning with an obsolete generator protocol, not an architecture verdict.

## Prepared evaluation matrix

Future runs must vary records, distance, distractors, query position, sequence length, value-vocabulary size, and collision policy; use >=1,000 examples/condition when feasible, multiple seeds, exact/token accuracy, answer-only loss, chance baseline, confidence intervals, and failure examples. Match tokens, steps, optimization, sequence length, and parameters before comparing architectures.
