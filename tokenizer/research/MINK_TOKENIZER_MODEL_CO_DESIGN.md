# MINK tokenizer/model co-design

The GQA implementation has tied embeddings/output weights. With hidden size `d`, vocabulary parameters are `V × d`; output logits still require `V` values per predicted position. The values in `reports/VOCABULARY_SWEEP.csv` were calculated with `mink_final_validation/src/gqa_model.py`'s actual `expected_parameter_count` formula.

At 48K, the 1024-d target has 49,152,000 vocabulary parameters and 313,467,904 total parameters. At 32K it has 32,768,000 vocabulary parameters and 297,083,904 total parameters, freeing 16,384,000 parameters only if a future, separately designed fixed-total-budget body uses them. The existing architecture is unchanged.

The 512-d pilot ranges from 24,719,872 total parameters at 16K to 49,295,872 at 64K. A smaller vocabulary reduces output-logit elements and BF16 logit-buffer bytes linearly, but may create longer sequences. No GPU training-speed or model-quality claim follows from these analytical counts.
