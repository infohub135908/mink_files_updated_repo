# Mission B.2 — Streaming Ingestion Report

## Design

`DirectoryCorpus` already reads files one at a time (`path.read_bytes()` per
file in `__iter__`); it does not accumulate all file contents in memory. Each
file becomes one logical document (or is split into fixed-size chunks if
`chunk_bytes` is set).

A single large file must be read fully into memory because BPE operates on
complete documents (pairs cannot be counted across chunk boundaries without
changing the objective).

## Boundary preservation

`chunk_bytes=None` (default): one document per file. Pairs never cross file
boundaries.

`chunk_bytes=N`: splits each file into N-byte chunks, each a separate document.
This DOES change the training objective (pairs cannot cross chunk boundaries).
The corpus fingerprint changes, making the difference detectable. Documented as
a versioned policy choice, not a transparent optimization.

## Tests

- `test_directory_corpus_chunk_boundary_changes_result`: confirms different
  chunk sizes produce different fingerprints.
- Chunk-size invariance of training results is NOT achieved when chunking
  changes boundaries (by design).

## Limitations

- No true byte-streaming for a single large file (must load it fully).
- No async or parallel file reading.
- `path.read_bytes()` is the I/O primitive.
"""