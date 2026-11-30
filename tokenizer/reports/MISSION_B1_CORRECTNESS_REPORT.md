# Mission B.1 — Correctness and Determinism Report

## 1. Test suite

`tokenizer/tests/test_bpe_mission_b.py` (13 tests) plus the existing
`tokenizer/tests/test_bpe_training.py` (10 tests). Both pass.

```
python -m pytest -q tests/test_bpe_mission_b.py tests/test_bpe_training.py
# 23 passed, 1 warning (anyio, third-party)
```

## 2. Exactness evidence

All candidate trainers (incremental, compact, weighted) produce **byte-identical
merge lists** to the reference trainer (`ByteBPETokenizer.train`) on:

- Mixed prose + code + full byte range (256 distinct bytes).
- Domain-weighted corpora (weights 1.0, 2.0).
- Repeated identical documents (weighted dedup exactness).
- Self-overlapping pairs (`"aaaaaa"`).
- All 256 byte values.
- Empty and one-byte documents.
- Periodic and Fibonacci-like sequences.
- Vocabulary exhaustion (small corpus, large target).

## 3. Adversarial coverage

The adversarial suite (in `test_bpe_mission_b.py`) covers: empty docs, one-byte
docs, all byte values, self-overlap, periodic/Fibonacci, hash-seed determinism,
vocabulary exhaustion, and artifact round-trip. Counts above 2^32 are not
physically tested; integer (Fraction) arithmetic is exact for the tested
weights.

## 4. Determinism

- `test_hash_seed_determinism`: training run in subprocesses with
  `PYTHONHASHSEED` 0/1/42 produced identical final 3 merges.
- `test_artifact_roundtrip_deterministic_hash`: identical corpus + config yields
  identical tokenizer hash across runs.
- Merge selection uses `min` over a dict keyed by a deterministic tuple, not
  set/dict iteration order.

## 5. Artifact hashing fix

`artifact_payload` previously included wall-clock `training.seconds` in the
manifest digest, making identical runs produce different digests. The digest
now covers semantic fields only (format, version, tokenizer, training minus
seconds). Operational metadata (seconds) is retained in the payload but excluded
from the digest. Validation in `load_training_artifact` recomputes the digest
over the same semantic subset.

## 6. Integer arithmetic

- Compact and weighted trainers use `Fraction` for domain weights and pair
  counts. No float is used in merge decisions.
- Reference and incremental trainers use floats for domain weights (existing
  behavior). For the tested weights (1.0, 0.8, 1.2, 1.8, 2.0, 2.2) results
  match exactly between float and Fraction paths.
- Overflow: Python ints/Fractions are arbitrary precision, so no silent
  wraparound. Native implementations (not available) would need checked widths.

## 7. DirectoryCorpus boundary issue (B.1.4)

`DirectoryCorpus.chunk_bytes` splits a file into fixed-size byte chunks and
treats each as a separate document. This changes the training objective: pairs
cannot cross chunk boundaries. Documented as a boundary-sensitive policy;
default (`chunk_bytes=None`) treats each file as one document. Fingerprint
changes when chunking changes, so the difference is detectable. Test
`test_directory_corpus_chunk_boundary_changes_result` confirms.

## 8. Limitations

- No native (Rust/C++) candidate could be built: no compiler is installed on
  this host. Architecture C/D classified as not implemented/not measured.
- Weighted dedup helps only for genuinely repeated units; for high-entropy or
  distinct documents it adds Fraction overhead.
- Counts above 2^32 not physically tested.
"""