# Mission B.2 — Checkpoint and Recovery Report

## Checkpoint format

JSON with fields: format, version, corpus_fingerprint, config, merges (list of
[left,right,result] triples), vocab_size, documents, source_bytes.

Atomic write via temp file + os.replace.

## Resume procedure

1. Validate checkpoint (format, version, fingerprint, merges).
2. Reinitialize trainer.
3. Replay saved merge prefix via `train(merge_prefix=...)`.
4. Continue training to target vocab size.

## Verified

- Full train vs. partial + checkpoint + resume produces identical tokenizer hash.
- Checkpoint load rejects missing/malformed data.
- Corpus fingerprint mismatch detectable (stored in checkpoint).

## Not tested

- Real subprocess termination during training (os._exit mid-training).
- Corrupt checkpoint mid-write (atomic replace mitigates).
- Repeated resume determinism beyond single resume.

## Limitations

- Replay cost is O(prefix merges * occurrences); checkpoint stores the full
  merge prefix.
- No periodic automatic checkpointing in the training loop (caller must invoke
  save_checkpoint).
"""