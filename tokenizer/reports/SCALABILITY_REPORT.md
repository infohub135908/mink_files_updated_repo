# Scalability report

## Synthetic workload generation

`generate_stress_corpus.py` produces fixed-size, seed-1729 profiles: repetitive, diverse, long-tail, mixed, and adversarial. It covers technical English, target programming languages, commands, configuration, paths, network data, hexadecimal, Unicode, identifiers and mixed documents. `test_stress_corpus.py` passed deterministic fixed-size/hash checks for all profiles.

## 100KB results

At 512 entries, fast BPE was reference-compatible on every workload and measured 608,895–658,382 B/s across repetitive, mixed, and diverse 102,400-byte workloads. Reference BPE measured 30,670–41,073 B/s. The speedup range was **15.11×–21.47×**. Compression was unchanged because emitted IDs were identical.

Trie Unigram reached 849,348–1,046,606 B/s on these workloads, but emitted more tokens than BPE. HBT remained slow (27,252–37,317 B/s) and emitted more tokens than BPE.

## 1MB clean retry

After Minecraft's Java process exited, the same 1MB mixed synthetic inference-only comparison completed successfully. The reference BPE encoder processed 1,048,576 bytes in 34.2550s (30,611 B/s); fast BPE processed the identical input and emitted the identical 603,564 IDs in 1.9837s (528,593 B/s): **17.27×** faster. Fast Unigram encoded at 1,097,271 B/s but emitted 703,144 tokens, versus BPE's 603,564.

Separate `tracemalloc` passes measured peak allocations of 160.7MB (reference BPE), 220.3MB (fast BPE), and 234.6MB (fast Unigram). All decoded outputs reconstructed exactly. This is a completed CPU-only synthetic benchmark, not a production throughput or model-training measurement.

## Vocabulary scaling

On a 100KB mixed synthetic training slice and a held-out 102,400-byte diverse synthetic test set, fast BPE improved from 0.7330 tokens/byte at 320 entries to 0.5669 at 512 and 0.3471 at 1024. Encode throughput declined from 552,458 B/s to 458,408 and 358,881 B/s as merge/rank structures grew. Training stayed 3.01–4.94 seconds, with ~49MB peak traced allocations. This shows a compression/speed trade-off, not an optimal production vocabulary size.
