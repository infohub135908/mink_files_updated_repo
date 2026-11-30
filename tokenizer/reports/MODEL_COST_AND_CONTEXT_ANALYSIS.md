# Model cost and context analysis

The current tied-embedding GQA control remains unchanged. Its vocabulary-independent body is 264,315,904 parameters, verified from `expected_parameter_count` in `mink_final_validation/src/gqa_model.py`. Exact 16K–64K counts remain in `VOCABULARY_SWEEP.csv`.

## Synthetic context estimates

Using the 102,400-byte mixed test at 512 vocabulary entries, bytes/token are:

| Candidate | Bytes/token | Estimated source bytes in 8,192-token context |
|---|---:|---:|
| Byte-BPE | 1.746 | ~14,302 |
| Byte-Unigram | 1.493 | ~12,230 |
| HBT | 1.643 | ~13,459 |

These estimates use only synthetic compression and are not production-context claims.

## Analytical compute trade-off

For `T` tokenizer positions, full-attention score work rises with `T²`, while common projections rise approximately linearly with `T`; tied-output vocabulary logits still scale with `T × V × d`. Increasing vocabulary can shorten `T` but raises vocabulary parameters (`V × d`) and logit work. Reducing vocabulary reverses those trade-offs. No GPU run or model training was performed, so this analysis does not claim training acceleration or quality improvement.
