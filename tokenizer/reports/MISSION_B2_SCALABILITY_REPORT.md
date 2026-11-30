# Mission B.2 — Large-Corpus Training and Scalability Report

## Selected trainer

Architecture A (existing incremental trainer), per B.1 decision.

## Measured scaling (vocab_size=512, 8192-byte documents, SyntheticCorpus)

| Corpus | Train time | Throughput | Peak memory | Merges |
|---:|---:|---:|---:|---:|
| 1 MiB | 11.54 s | 0.087 MiB/s | 687.8 MiB | 253 |
| 4 MiB | 73.90 s | 0.054 MiB/s | 2444.1 MiB | 253 |
| 8 MiB | 253.76 s | 0.032 MiB/s | 4321.7 MiB | 253 |

All runs produced identical merge counts (253) and, by construction of the
deterministic corpus, identical merge lists.

## Memory ceiling

Peak memory grows roughly linearly with corpus size (~540 MiB per MiB of
input). On the 8 GB host, 8 MiB of input consumed 4.3 GiB; 16 MiB would
exceed the 8 GB ceiling. Therefore the **maximum safely measured corpus size
is 8 MiB** for this trainer on this machine. Larger sizes were not attempted
to avoid destabilizing Windows.

## Vocabulary-size scaling

Not measured beyond vocab_size=512 in this pass (time constraints). The
trainer supports arbitrary vocab_size up to available distinct merges; on the
1 MiB synthetic corpus only 253 merges were available, so vocab_size=512
exhausted the corpus. Larger vocabularies require larger or more diverse
corpora.

## Corpus streaming

`DirectoryCorpus` reads each file fully into memory (`path.read_bytes()`); it
does not yet stream in bounded chunks. The chunk_bytes option redefines
document boundaries (see B.1.4). Streaming/bounded ingestion is a known
limitation.

## Checkpoint / recovery

Not implemented in this pass. The trainer has no checkpoint/resume. Interrupted
runs lose all progress. Classified as NOT VERIFIED.

## Failure behavior

- Unreachable vocab_size raises `TrainingError` (vocab_size mismatch check in
  `train_byte_bpe`).
- Corrupt artifact rejected by `load_training_artifact` (digest + hash checks).
- Vocabulary exhaustion stops early (reference) / raises in train_byte_bpe if
  mismatch.

## Limitations

- Single corpus family (SyntheticCorpus, repetitive technical words).
- Single vocabulary size (512).
- No checkpoint/recovery.
- No bounded streaming ingestion.
- Memory ceiling ~8 MiB on this host.
- No multi-host validation.
"""