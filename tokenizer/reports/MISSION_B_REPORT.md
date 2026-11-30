# MISSION B REPORT — NATIVE BYTE-BPE TRAINING PROTOTYPE

## Status

**PERFORMANCE VALIDATED**

Stage progression: NOT STARTED → SPECIFICATION COMPLETE → PROTOTYPE
IMPLEMENTED → CORRECTNESS VALIDATED → PERFORMANCE VALIDATED.

`INTEGRATION READY` is not claimed. A loaded artifact does encode a verified
v3 shard in `test_trained_artifact_integrates_with_storage`, and the API is
exported from `mink_tokenizer`, but no production MINK pipeline has adopted the
trainer. `PRODUCTION READY` is not claimed: training retains the corpus and
occurrence indexes in memory, and measured peak memory grows with corpus size.

## Scope

Mission B adds a native, deterministic byte-BPE training prototype:

* input is an ordered, re-iterable stream of byte documents;
* training is the existing reference-compatible incremental BPE trainer;
* vocabulary size is a required configuration value, not a hardcoded constant;
* every run records a boundary-sensitive corpus fingerprint and a tokenizer
  hash;
* artifacts are canonical JSON with an embedded manifest digest and an atomic
  write.

No external tokenizer implementation, pretrained artifact, GPT-Nano data, or
historical MICROCORE dataset is used. Corpora are synthetic or caller-provided
directories.

## Public API

Exported from `mink_tokenizer`:

| Name | Purpose |
|---|---|
| `TrainingCorpus` | Protocol: `corpus_id` property and `__iter__()` over bytes documents |
| `SequenceCorpus` | In-memory ordered documents, copied and validated at construction |
| `SyntheticCorpus` | Deterministic word/punctuation generator with a seed |
| `DirectoryCorpus` | Stable relative-path order, optional suffix filter and fixed-size chunking |
| `TrainingConfig` | `vocab_size` (≥ 259) and `implementation` (`incremental` or `reference`) |
| `TrainingRun` | Tokenizer, corpus ID/fingerprint, counts, seconds, config |
| `train_byte_bpe` | Iterates the corpus once, fingerprints while streaming, trains |
| `fingerprint_corpus` | Returns `(fingerprint, documents, source_bytes)` |
| `save_training_artifact` | Atomic canonical-JSON write; refuses overwrite by default |
| `load_training_artifact` | Verifies format, version, manifest digest, tokenizer hash, metadata, optional corpus fingerprint |
| `TrainingError` / `TrainingArtifactError` | Invalid inputs / invalid or corrupt artifacts |

The trainer accepts a `TrainingConfig` or a bare vocabulary size. A corpus is
iterated exactly once; the fingerprint is computed by the same generator that
feeds the trainer, so a one-shot corpus is supported and a corpus that is not
fully consumed is rejected.

## Correctness

`tests/test_bpe_training.py` (10 tests) covers:

1. **Determinism and configurable vocabularies.** Vocabulary sizes 259, 300,
   and 340 produce identical hashes across repeated runs; merge count is
   `vocab_size - 259`; special tokens are PAD/BOS/EOS 0/1/2; all 256 raw bytes
   round-trip; empty input encodes to no IDs; text round-trips.
2. **Incremental/reference equivalence.** On a 24-document synthetic corpus
   plus four byte-permutation documents, the incremental and reference
   trainers produce identical tokenizer dictionaries and hashes.
3. **Boundary-sensitive corpus fingerprint.** Content change, document
   reordering, and moving bytes across a document boundary all change the
   fingerprint; identical corpora produce identical fingerprints.
4. **One-shot corpus fingerprinting.** A corpus that can only be iterated once
   is accepted, and its fingerprint matches the equivalent sequence corpus.
5. **Artifact round-trip and overwrite protection.** Save, load, tokenizer-hash
   equality, sample encode equality, refusal to overwrite, explicit overwrite.
6. **Corruption rejection.** Mutated piece bytes, forged metadata with a
   recomputed manifest digest, metadata/tokenizer disagreement, invalid merge
   structure, wrong format, wrong version, truncation, and a wrong expected
   corpus fingerprint are all rejected.
7. **Directory corpus semantics.** Stable relative-path order, suffix filter,
   recursive discovery, fixed-size chunking, empty selection, and the
   distinction between a 259-token vocabulary and an impossible larger
   vocabulary on an empty corpus.
8. **Invalid configuration and documents.** Boolean/negative/too-small
   vocabulary sizes, unknown implementations, non-bytes documents, and empty
   corpus IDs are rejected.
9. **Storage integration.** A trained artifact is saved, loaded, used to write
   a v3 shard, verified, and every document decodes byte-exactly; the shard
   manifest records the artifact tokenizer hash.
10. **CLI round-trip.** `tools/train_bpe_corpus.py` trains, writes an artifact,
    and `--verify-only` re-verifies it.

## Artifact Format

```json
{
  "format": "mink_bpe_training_artifact",
  "version": 1,
  "tokenizer": {
    "format": "mink_tokenizer",
    "version": 1,
    "algorithm": "mink_byte_bpe",
    "special_tokens": {"<|pad|>": 0, "<|bos|>": 1, "<|eos|>": 2},
    "byte_offset": 3,
    "pieces_base64": ["...", "..."],
    "merges": [[3, 4, 259], "..."]
  },
  "training": {
    "corpus_id": "...",
    "corpus_fingerprint": "64 hex characters",
    "documents": 256,
    "source_bytes": 1048576,
    "seconds": 12.04,
    "tokenizer_sha256": "...",
    "vocab_size": 512,
    "merges": 253,
    "config": {"vocab_size": 512, "implementation": "incremental"}
  },
  "manifest_sha256": "SHA256(canonical JSON of the object above)"
}
```

The manifest digest covers the tokenizer and training metadata. The loader
recomputes it, then independently recomputes `tokenizer.tokenizer_hash()` and
compares it with `training.tokenizer_sha256`. It also requires
`training.vocab_size == tokenizer.vocab_size`,
`training.merges == len(tokenizer.merges)`, and
`config.vocab_size == tokenizer.vocab_size`. A forged manifest digest alone is
not sufficient because the tokenizer hash must also agree.

The artifact is written with `atomic_write_bytes`: a temporary file in the
target directory is fsynced and renamed, and an existing target is refused
unless `overwrite=True`.

## Performance

Tool: `tokenizer/tools/benchmark_bpe_training.py`. Every run is a fresh
subprocess. Each configuration is repeated twice, and the tool fails if the
tokenizer hash or corpus fingerprint differs between repeats.

Corpus: `SyntheticCorpus` with 4 KiB documents, vocabulary 512, seed
20261201. Training time is `run.seconds` (includes corpus fingerprinting).

| Target | Impl | Repeat | Docs | Source bytes | Train s | MiB/s | Peak WSET | Tokenizer hash (12) |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 0.25 MiB | incremental | 1 | 64 | 262,144 | 2.68 | 0.093 | 207.0 MiB | `4df6d4088013` |
| 0.25 MiB | incremental | 2 | 64 | 262,144 | 2.88 | 0.087 | 210.5 MiB | `4df6d4088013` |
| 1 MiB | incremental | 1 | 256 | 1,048,576 | 12.04 | 0.083 | 688.4 MiB | `a7a1b889b77e` |
| 1 MiB | incremental | 2 | 256 | 1,048,576 | 12.78 | 0.078 | 687.8 MiB | `a7a1b889b77e` |
| 4 MiB | incremental | 1 | 1,024 | 4,194,304 | 63.29 | 0.063 | 2,454.6 MiB | `13a3b4c5b03f` |
| 4 MiB | incremental | 2 | 1,024 | 4,194,304 | 69.64 | 0.057 | 2,449.8 MiB | `13a3b4c5b03f` |
| 0.25 MiB | reference | 1 | 64 | 262,144 | 11.21 | 0.022 | 56.7 MiB | `4df6d4088013` |
| 0.25 MiB | reference | 2 | 64 | 262,144 | 11.64 | 0.021 | 56.9 MiB | `4df6d4088013` |

Every repeated run produced an identical tokenizer hash, corpus fingerprint,
and sample-IDs hash. At 0.25 MiB the incremental and reference trainers
produced the same tokenizer hash (`4df6d408…`), the same corpus fingerprint
(`9ec8b85a…`), and the same sample-IDs hash (`03762080…`).

Scaling observations:

* Four times the source (0.25 → 1 MiB) cost about 4.4× the training time and
  about 3.3× the peak working set.
* Four times the source again (1 → 4 MiB) cost about 5.3–5.5× the training
  time and about 3.6× the peak working set.
* The reference trainer at 0.25 MiB was about 4.2× slower than the incremental
  trainer but used about 3.7× less peak memory (56.7 MiB vs 207.0 MiB). The
  incremental trainer trades memory for speed by retaining occurrence sets.
* The 4 MiB run peaked at 2.45 GiB. This host has 7.75 GiB of RAM and free
  physical memory fell below 0.5 GiB during that run; larger corpora were not
  attempted.

The benchmark records both `run.seconds` (training only, including corpus
fingerprinting) and process wall time. Peak memory is the OS peak working set
(`peak_wset`) of the worker process, not `tracemalloc`.

## Test Results

* `tests/test_bpe_training.py`: 10 passed.
* Full canonical suite: **59 passed in 109.08 s** (0:01:49), including the
  storage-integration test and all Mission A.2 storage tests.

## Limitations

1. **Training memory grows with corpus size.** The incremental trainer keeps
   per-document byte arrays, previous/next indexes, alive flags, pair counts,
   occurrence sets, and a heap. Measured peak working set is roughly 0.2 GiB at
   0.25 MiB of source, 0.7 GiB at 1 MiB, and higher at 4 MiB. This is a
   prototype limitation, not a streaming-training claim.
2. **Throughput is low.** On this host and synthetic corpus, training runs at
   roughly 0.08–0.09 MiB/s. The workload is single-threaded Python.
3. **No training checkpoint/resume.** A run either completes or is repeated
   from the start.
4. **Plain byte-BPE only.** The API does not expose domain-labelled training.
   The previous `domain_weights` knob was removed because plain byte documents
   only use the `general` domain, so it could not change merges and would have
   been misleading.
5. **Reference trainer is expensive.** The benchmark runs it only at the
   smallest size; the equivalence test covers the same algorithm on a smaller
   corpus.
6. **Single host and synthetic distribution.** Results are not universal
   throughput or capacity claims. The host was not quiet during the runs;
   light development activity overlapped the benchmark, so throughput is
   indicative. Peak working set is a high-water mark and is less sensitive to
   short competing load.
7. **No power-loss or process-crash testing for training.** Training is
   in-memory; only the final artifact write is atomic. A crash during training
   loses the run.

## Reproduction

```powershell
cd D:\code\mink\tokenizer
python -m pytest tests/test_bpe_training.py -q

$env:PYTHONPATH = 'D:\code\mink\tokenizer\src'
python tokenizer\tools\benchmark_bpe_training.py `
    --sizes-mib 0.25,1,4 --vocab-size 512 --doc-bytes 4096 `
    --repeats 2 --implementations incremental --include-reference `
    --output tokenizer\benchmarks\mission_b\BPE_TRAINING_SCALABILITY.csv

python tokenizer\tools\train_bpe_corpus.py `
    --documents 64 --doc-bytes 4096 --vocab-size 512 `
    --output tokenizer\artifacts\mission_b_synthetic_v512.json
python tokenizer\tools\train_bpe_corpus.py --verify-only `
    --output tokenizer\artifacts\mission_b_synthetic_v512.json
```

## Verdict

Mission B is a working prototype with validated correctness, deterministic
output, verifiable serialization, and measured performance. It is not a
production streaming trainer, and it is not claimed to be integration-ready for
the main MINK pipeline.
