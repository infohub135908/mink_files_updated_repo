# Mission A baseline

This validation used the existing native 512-vocabulary Byte-BPE artifact, not a model architecture change. The input was `benchmarks/generated/mixed_1m.bin` (1,048,576 bytes, SHA-256 `f62c8d0ebc8e6768e4cfae551bcb98b1a570746da5c485c70bcd06e6fc770604`). The tokenizer artifact SHA-256 was `73b88f8af68a3ad90c50c50285a1c7429efa3edf5670bbaaf08346944c8a517c`.

The baseline whole-document Fast BPE run reconstructed the input exactly and emitted 603,564 tokens. Its observed fresh-process peak was 282,198,016 private bytes (269.1 MiB) and 299,782,144 RSS bytes. This is the comparison point for the streaming work, not a claim about a model inference workload.

All process runs are recorded under `tokenizer/benchmarks/mission_a/`; the compact comparison table is `MEMORY_SCALABILITY_RESULTS.csv`.
