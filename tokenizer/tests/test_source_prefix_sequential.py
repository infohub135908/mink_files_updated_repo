"""A.2.2: sequential source-prefix verification and corruption scenarios."""
from __future__ import annotations

import csv
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from support import ROOT, build_tokenizer, make_documents
from mink_tokenizer.streaming import (SourceDocument, TokenShardWriter,
                                      encode_documents)
from mink_tokenizer.storage import SourceMismatchError

BENCHMARKS = ROOT / "benchmarks" / "mission_a2"


def _partial(root: Path, tokenizer, documents, count: int, shard_id: str = "prefix") -> TokenShardWriter:
    writer = TokenShardWriter(root, shard_id, tokenizer, commit_every_documents=10)
    try:
        for document in documents[:count]:
            encoded = tokenizer.encode_bytes(document.data)
            writer.write(document, encoded.ids, encoded.offsets)
        writer.commit()
    finally:
        writer.abandon()
    return writer


def _resume(root: Path, tokenizer, documents, shard_id: str = "prefix"):
    writer = TokenShardWriter(root, shard_id, tokenizer, resume=True, commit_every_documents=10)
    try:
        result = encode_documents(documents, tokenizer, writer)
        return writer, result
    except BaseException:
        writer.abandon()
        raise


def _run_scenario(name: str, mutate, expect_success: bool) -> dict:
    tokenizer = build_tokenizer(); documents = make_documents(100, seed=101, min_size=1, max_size=128)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp); _partial(root, tokenizer, documents, 60)
        candidate = mutate(documents)
        started = time.perf_counter()
        writer = TokenShardWriter(root, "prefix", tokenizer, resume=True, commit_every_documents=10)
        try:
            result = encode_documents(candidate, tokenizer, writer)
            elapsed = time.perf_counter() - started
            if not expect_success: raise AssertionError(f"{name}: expected SourceMismatchError")
            return {"scenario": name, "outcome": "accepted", "replay_records": writer.stats["resume_index_records_read"],
                    "replay_bytes": writer.stats["resume_index_bytes_read"], "seconds": round(elapsed, 6),
                    "processed": result["processed_documents"]}
        except SourceMismatchError:
            elapsed = time.perf_counter() - started
            if expect_success: raise
            return {"scenario": name, "outcome": "rejected", "replay_records": writer.stats["resume_index_records_read"],
                    "replay_bytes": writer.stats["resume_index_bytes_read"], "seconds": round(elapsed, 6),
                    "processed": 0}
        finally:
            if not writer._closed: writer.abandon()


def test_valid_prefix_is_sequential():
    tokenizer = build_tokenizer(); documents = make_documents(100, seed=103, min_size=1, max_size=128)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp); _partial(root, tokenizer, documents, 60)
        writer, result = _resume(root, tokenizer, documents)
        assert result["verified_resume_documents"] == 60
        assert result["processed_documents"] == 40
        assert writer.stats["resume_index_records_read"] == 60
        assert writer.stats["resume_index_bytes_read"] > 0
        # The cursor must not have read beyond the committed prefix.
        assert writer.stats["resume_index_records_read"] == 60


def test_out_of_order_replay_rejected():
    tokenizer = build_tokenizer(); documents = make_documents(10, seed=107)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp); _partial(root, tokenizer, documents, 5)
        writer = TokenShardWriter(root, "prefix", tokenizer, resume=True)
        try:
            writer.verify_source_prefix(documents[1], 1)
        except SourceMismatchError:
            pass
        else:
            raise AssertionError("out-of-order replay was accepted")
        finally:
            writer.abandon()


SCENARIOS = [
    ("valid_unchanged", lambda docs: docs, True),
    ("modified_content", lambda docs: docs[:30] + [SourceDocument(docs[30].document_id, docs[30].data + b"!", docs[30].source_id)] + docs[31:], False),
    ("changed_document_id", lambda docs: docs[:10] + [SourceDocument("changed-id", docs[10].data, docs[10].source_id)] + docs[11:], False),
    ("reordered_documents", lambda docs: docs[:10] + [docs[11], docs[10]] + docs[12:], False),
    ("inserted_document", lambda docs: docs[:5] + [SourceDocument("inserted", b"new", "synthetic-test")] + docs[5:], False),
    ("removed_document", lambda docs: docs[:20] + docs[21:], False),
    ("truncated_source", lambda docs: docs[:50], False),
    ("changed_source_metadata", lambda docs: docs[:15] + [SourceDocument(docs[15].document_id, docs[15].data, "different-source")] + docs[16:], False),
]


def test_resume_scenarios():
    """All eight resume mutation scenarios, and the raw evidence CSV."""
    BENCHMARKS.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, mutate, expect_success in SCENARIOS:
        row = _run_scenario(name, mutate, expect_success)
        rows.append(row)
        assert row["outcome"] == ("accepted" if expect_success else "rejected"), row
        if expect_success:
            assert row["processed"] == 40, row
            assert row["replay_records"] == 60, row
        else:
            assert row["replay_records"] > 0, row
            assert row["processed"] == 0, row
    with (BENCHMARKS / "SOURCE_PREFIX_SCENARIOS.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main() -> None:
    BENCHMARKS.mkdir(parents=True, exist_ok=True)
    passed = failed = 0
    for test in (test_valid_prefix_is_sequential, test_out_of_order_replay_rejected,
                 test_resume_scenarios):
        try:
            test(); passed += 1; print(f"PASS {test.__name__}")
        except Exception as exc:
            failed += 1; print(f"FAIL {test.__name__}: {exc}")
            import traceback; traceback.print_exc()
    print(f"Results: {passed} passed, {failed} failed")
    if failed: sys.exit(1)


if __name__ == "__main__": main()
