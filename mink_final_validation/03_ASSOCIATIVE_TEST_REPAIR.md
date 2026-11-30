# Associative retrieval repair

The prior generator sampled duplicate keys accidentally and optimized next-token prediction over filler, so it was not a clean memory test.

`unique_associative` now emits records `[key,value,SEP]`, controlled filler, then `[QUERY,key,answer]`. Keys are sampled without replacement; each has exactly one value. Training uses only the logit at the query key position to predict the answer—no record/filler/query transitions contribute to the retrieval loss. Keys/values are regenerated every batch.

Collision is separate and explicit: record two repeats of one key and define **last preceding record wins**. It is not mixed with the unique-key score.

Executed validation: generator tests passed unique keys, dimensions, collision metadata, and code-like protocol. GQA, 1,000 steps, four records, four distractors, distance 8, seed 0: exact answer accuracy **0.046875**; chance is about 1/64. Extending the same run to 5,000 steps reached only **.218750**; the MHA comparison reached **.171875**. This is a failed retrieval experiment. It does not establish that GQA lacks associative retrieval, but it blocks treating the previous malformed task or this small run as a pass.

Next AMD pilot grid: records 2/4/8/16; distance 8/32/128/512; distractors 0/16/64; query at multiple positions; collision scores reported separately; three seeds; train and held-out combinations separated.
