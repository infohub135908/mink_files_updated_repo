"""Shared, synthetic-only helpers for the Mission A.2 / Mission B tests."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
FIXTURES = ROOT / "corpus" / "fixtures"
if str(SRC) not in sys.path: sys.path.insert(0, str(SRC))
if str(FIXTURES) not in sys.path: sys.path.insert(0, str(FIXTURES))

from fixture_loader import fixture_documents  # noqa: E402
from mink_tokenizer.bpe import ByteBPETokenizer  # noqa: E402
from mink_tokenizer.bpe_fast import FastByteBPETokenizer  # noqa: E402
from mink_tokenizer.streaming import (SourceDocument, TokenShardWriter,  # noqa: E402
                                      _OFFSET_RECORD, _FILES_V2, _FILES_V3,
                                      _INITIAL_COMMIT_HASH, _INITIAL_SOURCE_HASH,
                                      _line_bytes, _row_from_line)
from mink_tokenizer.storage import (atomic_write_bytes, canonical_json_bytes,  # noqa: E402
                                    fsync_handle, hash_file_streaming, sha256_bytes)


def build_tokenizer(vocab_size: int = 340) -> FastByteBPETokenizer:
    reference = ByteBPETokenizer.train(fixture_documents(3), vocab_size)
    return FastByteBPETokenizer.from_reference(reference)


def make_documents(count: int, *, seed: int = 1, min_size: int = 1, max_size: int = 256) -> list[SourceDocument]:
    import random
    rng = random.Random(seed)
    documents = []
    for index in range(count):
        size = rng.randrange(min_size, max_size + 1)
        documents.append(SourceDocument(f"doc-{index:06d}", bytes(rng.randrange(256) for _ in range(size)), "synthetic-test"))
    return documents


def document_stream(count: int, *, seed: int = 1, size: int = 64):
    """Yield documents incrementally; never materialise the whole corpus."""
    import random
    rng = random.Random(seed)
    for index in range(count):
        yield SourceDocument(f"doc-{index:08d}", bytes(rng.randrange(256) for _ in range(size)), "synthetic-stream")


def write_shard(root: Path, shard_id: str, tokenizer, documents, **kwargs) -> dict:
    from mink_tokenizer.streaming import encode_documents
    writer = TokenShardWriter(root, shard_id, tokenizer, **kwargs)
    try:
        return encode_documents(documents, tokenizer, writer)
    except BaseException:
        writer.abandon()
        raise


def downgrade_v3_to_v2(source: Path, destination: Path) -> Path:
    """Create a genuine format-v2 copy of a published v3 shard (test fixture only)."""
    source = Path(source); destination = Path(destination)
    if destination.exists(): shutil.rmtree(destination)
    destination.mkdir(parents=True)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    for name in _FILES_V2:
        shutil.copyfile(source / name, destination / name)
    if manifest.get("offset_mode") == "stored":
        shutil.copyfile(source / "offsets.bin", destination / "offsets.bin")
    # Rewrite the commit log as a v2-shaped single commit.
    index_rows = []
    with (destination / "index.jsonl").open("rb") as handle:
        while line := handle.readline():
            index_rows.append(_row_from_line(line, destination / "index.jsonl"))
    if index_rows:
        record = {"record_version": 1, "sequence": 1, "previous_commit_hash": _INITIAL_COMMIT_HASH,
                  "documents": manifest["documents"], "tokens": manifest["tokens"],
                  "source_bytes": manifest["source_bytes"], "ids_bytes": manifest["ids_bytes"],
                  "index_bytes": manifest["index_bytes"], "offsets_bytes": manifest["offsets_bytes"],
                  "source_prefix_hash": manifest["source_prefix_hash"],
                  "last_document_id": index_rows[-1]["document_id"]}
        record["commit_sha256"] = sha256_bytes(canonical_json_bytes(record))
        with (destination / "commits.jsonl").open("wb") as handle:
            handle.write(_line_bytes(record)); fsync_handle(handle)
    else:
        (destination / "commits.jsonl").touch()
    v2 = {key: value for key, value in manifest.items() if key not in ("files", "index_off_bytes", "offset_index", "commit_sequence", "completed")}
    v2["version"] = 2
    files = {name: hash_file_streaming(destination / name) for name in _FILES_V2}
    if manifest.get("offset_mode") == "stored": files["offsets.bin"] = hash_file_streaming(destination / "offsets.bin")
    v2 |= {"completed": True, "commit_sequence": 1 if index_rows else 0, "files": files}
    atomic_write_bytes(destination / "manifest.json", canonical_json_bytes(v2))
    seal = {"format": "mink_token_shard_seal", "version": 1,
            "manifest_sha256": hash_file_streaming(destination / "manifest.json"), "files": files}
    seal["seal_sha256"] = sha256_bytes(canonical_json_bytes(seal))
    atomic_write_bytes(destination / "SEAL", canonical_json_bytes(seal))
    return destination


def rebuild_offset_index(shard: Path) -> None:
    """Rebuild index.off from the authoritative JSONL index (test helper)."""
    with (shard / "index.jsonl").open("rb") as index, (shard / "index.off").open("wb") as offsets:
        offset = 0
        while line := index.readline():
            row = _row_from_line(line, shard / "index.jsonl")
            offsets.write(_OFFSET_RECORD.pack(offset, row["ids_byte_start"], row["token_start"],
                                               row["token_count"], row["source_bytes"]))
            offset += len(line)
        fsync_handle(offsets)


def reseal(shard: Path) -> None:
    """Recompute manifest/SEAL hashes after an intentional corruption test."""
    manifest = json.loads((shard / "manifest.json").read_text(encoding="utf-8"))
    files = {name: hash_file_streaming(shard / name) for name in manifest["files"]}
    manifest["files"] = files
    atomic_write_bytes(shard / "manifest.json", canonical_json_bytes(manifest), overwrite=True)
    seal = {"format": "mink_token_shard_seal", "version": 1,
            "manifest_sha256": hash_file_streaming(shard / "manifest.json"), "files": files}
    seal["seal_sha256"] = sha256_bytes(canonical_json_bytes(seal))
    atomic_write_bytes(shard / "SEAL", canonical_json_bytes(seal), overwrite=True)
