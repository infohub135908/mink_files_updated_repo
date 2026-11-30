"""A.2.6: expanded process-crash failpoints at data, commit, metadata, publication, recovery, and resume boundaries."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from support import FIXTURES, SRC, build_tokenizer, make_documents
from mink_tokenizer.streaming import (TokenShardReader, TokenShardWriter,
                                      _load_commits, _small_json, _validate_index,
                                      encode_documents, recover_shard)
from mink_tokenizer.storage import hash_file_streaming

WRITER_FAILPOINTS = [
    "before_ids", "partial_ids", "after_ids", "after_ids_flush",
    "partial_offsets", "after_offsets",
    "before_index", "partial_index", "during_index", "after_index", "after_index_off",
    "before_data_sync", "after_data_sync",
    "before_commit_append", "partial_commit", "during_commit", "after_commit",
    "during_manifest", "partial_manifest", "after_manifest",
    "during_seal", "partial_seal", "after_seal",
    "before_publish", "after_publish",
]


def _writer_script(root: Path, failpoint: str, offset_mode: str, count: int = 5) -> str:
    return f'''
import sys
sys.path.insert(0, r"{SRC}")
sys.path.insert(0, r"{FIXTURES}")
from fixture_loader import fixture_documents
from mink_tokenizer.bpe import ByteBPETokenizer
from mink_tokenizer.bpe_fast import FastByteBPETokenizer
from mink_tokenizer.streaming import SourceDocument, TokenShardWriter, encode_documents
reference = ByteBPETokenizer.train(fixture_documents(3), 340)
tokenizer = FastByteBPETokenizer.from_reference(reference)
documents = [SourceDocument(f"doc-{{index:06d}}", bytes((index * 13 + j) % 256 for j in range(48)), "synthetic-test") for index in range({count})]
writer = TokenShardWriter(r"{root}", "test", tokenizer, commit_every_documents={count}, offset_mode="{offset_mode}", failpoint="{failpoint}")
encode_documents(documents, tokenizer, writer)
'''


def _run(script: str, timeout: float = 60) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=timeout)


def _crash_documents(count: int = 5):
    from mink_tokenizer.streaming import SourceDocument
    return [SourceDocument(f"doc-{index:06d}", bytes((index * 13 + j) % 256 for j in range(48)), "synthetic-test") for index in range(count)]


def _verify_recovered(root: Path, tokenizer) -> tuple[str, int]:
    published = root / "test"
    stage = root / "test.stage"
    if published.exists():
        reader = TokenShardReader(root, "test", tokenizer); reader.verify()
        return "published", reader.manifest["documents"]
    assert stage.is_dir(), "recovery produced neither a published shard nor a stage"
    config = _small_json(stage / "stage.json")
    state = _load_commits(stage, config, repair_tail=True)
    width = 2 if config["token_dtype"] == "uint16_le" else 4
    _validate_index(stage, state, width, config["offset_mode"], version=int(config["version"]))
    for name, length in (("ids.bin", state["ids_bytes"]), ("index.jsonl", state["index_bytes"]), ("index.off", state["index_off_bytes"])):
        assert (stage / name).stat().st_size == length, name
    return "stage", state["documents"]


def _writer_failpoints() -> int:
    tokenizer = build_tokenizer()
    passed = failed = 0
    for failpoint in WRITER_FAILPOINTS:
        offset_mode = "stored" if failpoint in ("partial_offsets", "after_offsets") else "derived"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = _run(_writer_script(root, failpoint, offset_mode))
            if result.returncode != 86:
                print(f"FAIL {failpoint}: expected exit 86, got {result.returncode}\n{result.stderr[-800:]}")
                failed += 1; continue
            try:
                location, count = _verify_recovered(root, tokenizer)
            except Exception as exc:
                print(f"FAIL {failpoint}: recovery error: {exc}")
                failed += 1; continue
            expected = 5 if failpoint in ("after_commit", "during_manifest", "partial_manifest", "after_manifest", "during_seal", "partial_seal", "after_seal", "before_publish", "after_publish") else 0
            if count not in (0, 5):
                print(f"FAIL {failpoint}: partial committed state {count}"); failed += 1; continue
            if failpoint in ("after_commit", "after_manifest", "after_seal", "before_publish", "after_publish") and count != 5:
                print(f"FAIL {failpoint}: lost committed documents ({count})"); failed += 1; continue
            if failpoint in ("before_ids", "partial_ids", "after_ids", "after_ids_flush", "before_index", "partial_index", "during_index", "after_index", "after_index_off", "before_data_sync", "before_commit_append", "partial_commit", "during_commit") and count != 0:
                print(f"FAIL {failpoint}: uncommitted data was accepted ({count})"); failed += 1; continue
            passed += 1; print(f"PASS {failpoint}: recovered {location} with {count} documents")
    print(f"Writer failpoints: {passed} passed, {failed} failed")
    return failed


def test_writer_failpoints():
    failed = _writer_failpoints()
    assert failed == 0, f"{failed} writer failpoints failed"


def _recovery_failpoints() -> int:
    tokenizer = build_tokenizer(); failed = 0
    # Torn commit tail: recovery may be interrupted before/after truncation.
    for recovery_point in ("recovery_before_truncate", "recovery_after_truncate"):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = _run(_writer_script(root, "partial_commit", "derived"))
            assert result.returncode == 86, (result.returncode, result.stderr[-500:])
            script = f'''
import sys
sys.path.insert(0, r"{SRC}")
from mink_tokenizer.streaming import recover_shard
recover_shard(r"{root}", "test", reclaim_stale_lock=True, failpoint="{recovery_point}")
'''
            result = _run(script)
            if result.returncode != 87:
                print(f"FAIL {recovery_point}: expected exit 87, got {result.returncode}\n{result.stderr[-500:]}"); failed += 1; continue
            recover_shard(root, "test", tokenizer=tokenizer, reclaim_stale_lock=True)
            try:
                location, count = _verify_recovered(root, tokenizer)
                assert count == 0
                print(f"PASS {recovery_point}: recovered {location} with {count} documents")
            except Exception as exc:
                print(f"FAIL {recovery_point}: {exc}"); failed += 1
    # Sealed stage: recovery may be interrupted before/after publication.
    for recovery_point in ("recovery_before_publish", "recovery_after_publish"):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = _run(_writer_script(root, "after_seal", "derived"))
            assert result.returncode == 86, (result.returncode, result.stderr[-500:])
            script = f'''
import sys
sys.path.insert(0, r"{SRC}")
from mink_tokenizer.streaming import recover_shard
recover_shard(r"{root}", "test", reclaim_stale_lock=True, failpoint="{recovery_point}")
'''
            result = _run(script)
            if result.returncode != 87:
                print(f"FAIL {recovery_point}: expected exit 87, got {result.returncode}\n{result.stderr[-500:]}"); failed += 1; continue
            recover_shard(root, "test", tokenizer=tokenizer, reclaim_stale_lock=True)
            try:
                location, count = _verify_recovered(root, tokenizer)
                assert count == 5
                print(f"PASS {recovery_point}: recovered {location} with {count} documents")
            except Exception as exc:
                print(f"FAIL {recovery_point}: {exc}"); failed += 1
    print(f"Recovery failpoints: {4 - failed} passed, {failed} failed")
    return failed


def test_recovery_failpoints():
    failed = _recovery_failpoints()
    assert failed == 0, f"{failed} recovery failpoints failed"


def _resume_failpoints() -> int:
    tokenizer = build_tokenizer(); documents = _crash_documents(10); failed = 0
    for resume_point in ("resume_after_verify", "resume_before_write"):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            partial = TokenShardWriter(root, "test", tokenizer, commit_every_documents=5)
            try:
                for document in documents[:5]:
                    encoded = tokenizer.encode_bytes(document.data); partial.write(document, encoded.ids, encoded.offsets)
                partial.commit()
            finally:
                partial.abandon()
            script = f'''
import sys
sys.path.insert(0, r"{SRC}")
sys.path.insert(0, r"{FIXTURES}")
from fixture_loader import fixture_documents
from mink_tokenizer.bpe import ByteBPETokenizer
from mink_tokenizer.bpe_fast import FastByteBPETokenizer
from mink_tokenizer.streaming import SourceDocument, TokenShardWriter, encode_documents
reference = ByteBPETokenizer.train(fixture_documents(3), 340)
tokenizer = FastByteBPETokenizer.from_reference(reference)
documents = [SourceDocument(f"doc-{{index:06d}}", bytes((index * 13 + j) % 256 for j in range(48)), "synthetic-test") for index in range(10)]
writer = TokenShardWriter(r"{root}", "test", tokenizer, resume=True, failpoint="{resume_point}")
encode_documents(documents, tokenizer, writer)
'''
            result = _run(script)
            if result.returncode != 86:
                print(f"FAIL {resume_point}: expected exit 86, got {result.returncode}\n{result.stderr[-500:]}"); failed += 1; continue
            recover_shard(root, "test", tokenizer=tokenizer, reclaim_stale_lock=True)
            resumed = TokenShardWriter(root, "test", tokenizer, resume=True)
            try:
                encode_documents(documents, tokenizer, resumed)
            finally:
                if not resumed._closed: resumed.abandon()
            reader = TokenShardReader(root, "test", tokenizer); reader.verify()
            if reader.manifest["documents"] != 10:
                print(f"FAIL {resume_point}: expected 10 documents, got {reader.manifest['documents']}"); failed += 1
            else:
                print(f"PASS {resume_point}: resumed to 10 documents")
    print(f"Resume failpoints: {2 - failed} passed, {failed} failed")
    return failed


def test_resume_failpoints():
    failed = _resume_failpoints()
    assert failed == 0, f"{failed} resume failpoints failed"


def main() -> None:
    failed = _writer_failpoints() + _recovery_failpoints() + _resume_failpoints()
    if failed: sys.exit(1)


if __name__ == "__main__": main()
