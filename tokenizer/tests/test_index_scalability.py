"""A.2.1: scalable duplicate detection, catalog recovery, and index scaling."""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from support import (FIXTURES, ROOT, SRC, build_tokenizer, make_documents,
                     reseal, write_shard)
from mink_tokenizer.streaming import (SourceDocument, TokenShardReader,
                                      TokenShardWriter, encode_documents,
                                      read_shard, recover_shard)
from mink_tokenizer.storage import SourceMismatchError, RecoveryError

BENCHMARKS = ROOT / "benchmarks" / "mission_a2"


def _partial(root: Path, shard_id: str, tokenizer, documents, count: int, **kwargs) -> TokenShardWriter:
    writer = TokenShardWriter(root, shard_id, tokenizer, **kwargs)
    try:
        for document in documents[:count]:
            encoded = tokenizer.encode_bytes(document.data)
            writer.write(document, encoded.ids, encoded.offsets)
        writer.commit()
    finally:
        writer.abandon()
    return writer


def test_duplicate_within_new_shard():
    tokenizer = build_tokenizer(); documents = make_documents(10, seed=21)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp); writer = TokenShardWriter(root, "dup", tokenizer)
        try:
            first = tokenizer.encode_bytes(documents[0].data)
            writer.write(documents[0], first.ids, first.offsets)
            try:
                writer.write(documents[0], first.ids, first.offsets)
            except SourceMismatchError:
                pass
            else:
                raise AssertionError("duplicate ID within a new shard was accepted")
        finally:
            writer.abandon()


def test_duplicate_across_resume_and_restart():
    tokenizer = build_tokenizer(); documents = make_documents(40, seed=23)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        _partial(root, "resume", tokenizer, documents, 25, commit_every_documents=5)
        resumed = TokenShardWriter(root, "resume", tokenizer, resume=True, commit_every_documents=5)
        try:
            for document in documents[:25]: resumed.verify_source_prefix(document, int(document.document_id.split("-")[-1]))
            duplicate = SourceDocument(documents[3].document_id, b"different bytes", "synthetic-test")
            encoded = tokenizer.encode_bytes(duplicate.data)
            try:
                resumed.write(duplicate, encoded.ids, encoded.offsets)
            except SourceMismatchError:
                pass
            else:
                raise AssertionError("duplicate ID across resume was accepted")
        finally:
            resumed.abandon()
        # A second restart must still reject the duplicate.
        resumed2 = TokenShardWriter(root, "resume", tokenizer, resume=True)
        try:
            for document in documents[:25]: resumed2.verify_source_prefix(document, int(document.document_id.split("-")[-1]))
            duplicate = SourceDocument(documents[9].document_id, b"again", "synthetic-test")
            encoded = tokenizer.encode_bytes(duplicate.data)
            try: resumed2.write(duplicate, encoded.ids, encoded.offsets)
            except SourceMismatchError: pass
            else: raise AssertionError("duplicate ID after restart was accepted")
        finally:
            resumed2.abandon()


def test_duplicate_after_crash_recovery():
    tokenizer = build_tokenizer()
    documents = [SourceDocument(f"doc-{index:06d}", bytes((index * 17 + j) % 256 for j in range(32)), "synthetic-test") for index in range(12)]
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        script = f'''
import sys
sys.path.insert(0, r"{SRC}")
sys.path.insert(0, r"{FIXTURES}")
from fixture_loader import fixture_documents
from mink_tokenizer.bpe import ByteBPETokenizer
from mink_tokenizer.bpe_fast import FastByteBPETokenizer
from mink_tokenizer.streaming import SourceDocument, TokenShardWriter
reference = ByteBPETokenizer.train(fixture_documents(3), 340)
tokenizer = FastByteBPETokenizer.from_reference(reference)
writer = TokenShardWriter(r"{root}", "crash", tokenizer, commit_every_documents=4, failpoint="after_commit")
for index in range(12):
    data = bytes((index * 17 + j) % 256 for j in range(32))
    document = SourceDocument(f"doc-{{index:06d}}", data, "synthetic-test")
    encoded = tokenizer.encode_bytes(document.data)
    writer.write(document, encoded.ids, encoded.offsets)
'''
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
        assert result.returncode == 86, (result.returncode, result.stderr[-500:])
        recovered = recover_shard(root, "crash", tokenizer=tokenizer, reclaim_stale_lock=True)
        assert recovered.name.endswith(".stage")
        resumed = TokenShardWriter(root, "crash", tokenizer, resume=True)
        try:
            for index in range(4): resumed.verify_source_prefix(documents[index], index)
            duplicate = SourceDocument(documents[1].document_id, b"duplicate after recovery", "synthetic-test")
            encoded = tokenizer.encode_bytes(duplicate.data)
            try: resumed.write(duplicate, encoded.ids, encoded.offsets)
            except SourceMismatchError: pass
            else: raise AssertionError("duplicate ID after recovery was accepted")
        finally:
            resumed.abandon()


def test_corrupt_catalog_is_rebuilt():
    tokenizer = build_tokenizer(); documents = make_documents(30, seed=31)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        _partial(root, "catalog", tokenizer, documents, 15, commit_every_documents=5)
        (root / "catalog.stage" / "catalog.sqlite").write_bytes(b"not a sqlite database")
        resumed = TokenShardWriter(root, "catalog", tokenizer, resume=True, commit_every_documents=5)
        try:
            encode_documents(documents, tokenizer, resumed)
        finally:
            if not resumed._closed: resumed.abandon()
        rows = list(read_shard(root, "catalog", tokenizer))
        assert len(rows) == len(documents)


def test_missing_and_truncated_offset_index_are_rebuilt_on_resume():
    tokenizer = build_tokenizer(); documents = make_documents(20, seed=37)
    for mode in ("missing", "truncated"):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _partial(root, "offset", tokenizer, documents, 10, commit_every_documents=5)
            path = root / "offset.stage" / "index.off"
            if mode == "missing": path.unlink()
            else: path.write_bytes(path.read_bytes()[:-5])
            resumed = TokenShardWriter(root, "offset", tokenizer, resume=True, commit_every_documents=5)
            try:
                encode_documents(documents, tokenizer, resumed)
            finally:
                if not resumed._closed: resumed.abandon()
            rows = list(read_shard(root, "offset", tokenizer))
            assert len(rows) == len(documents), mode
            assert (root / "offset" / "index.off").stat().st_size == len(documents) * 32


def test_corrupt_jsonl_index_is_rejected():
    tokenizer = build_tokenizer(); documents = make_documents(10, seed=41)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp); write_shard(root, "bad", tokenizer, documents)
        path = root / "bad" / "index.jsonl"
        data = path.read_bytes(); path.write_bytes(data[: len(data) // 2])
        try: TokenShardReader(root, "bad", tokenizer).verify()
        except Exception: pass
        else: raise AssertionError("truncated JSONL index was accepted")


def test_duplicate_id_in_published_index_is_rejected():
    tokenizer = build_tokenizer(); documents = make_documents(20, seed=43)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp); write_shard(root, "dup-index", tokenizer, documents)
        path = root / "dup-index" / "index.jsonl"
        lines = path.read_bytes().splitlines(keepends=True)
        first = json.loads(lines[0].decode("utf-8"))
        duplicate = json.loads(lines[10].decode("utf-8"))
        duplicate["document_id"] = first["document_id"]
        lines[10] = (json.dumps(duplicate, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        path.write_bytes(b"".join(lines))
        reseal(root / "dup-index")
        try: TokenShardReader(root, "dup-index", tokenizer).verify()
        except Exception: pass
        else: raise AssertionError("published index with a duplicate document ID was accepted")


def test_large_duplicate_detection_is_not_quadratic():
    tokenizer = build_tokenizer(); documents = make_documents(4000, seed=47, min_size=4, max_size=32)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp); writer = TokenShardWriter(root, "large-dup", tokenizer, commit_every_documents=200)
        started = time.perf_counter()
        try:
            for document in documents:
                encoded = tokenizer.encode_bytes(document.data)
                writer.write(document, encoded.ids, encoded.offsets)
            duplicate = SourceDocument(documents[1234].document_id, b"duplicate", "synthetic-test")
            encoded = tokenizer.encode_bytes(duplicate.data)
            try: writer.write(duplicate, encoded.ids, encoded.offsets)
            except SourceMismatchError: pass
            else: raise AssertionError("large-shard duplicate was accepted")
        finally:
            writer.abandon()
        elapsed = time.perf_counter() - started
        assert elapsed < 30, f"large duplicate detection took {elapsed:.1f}s"


def test_large_unique_index_and_scaling():
    tokenizer = build_tokenizer()
    BENCHMARKS.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for count in (500, 1000, 2000, 4000):
            documents = make_documents(count, seed=100 + count, min_size=8, max_size=64)
            shard = f"scale-{count}"
            started = time.perf_counter()
            write_shard(root, shard, tokenizer, documents, commit_every_documents=100)
            write_seconds = time.perf_counter() - started
            reader = TokenShardReader(root, shard, tokenizer); started = time.perf_counter(); reader.verify(); verify_seconds = time.perf_counter() - started
            reader.reset_stats()
            started = time.perf_counter()
            for ordinal in (0, count // 2, count - 1): reader.get_document(ordinal)
            lookup_seconds = time.perf_counter() - started
            rows.append({"documents": count, "write_seconds": round(write_seconds, 6),
                         "write_docs_per_second": round(count / write_seconds, 2),
                         "verify_seconds": round(verify_seconds, 6),
                         "verify_docs_per_second": round(count / verify_seconds, 2),
                         "three_lookups_seconds": round(lookup_seconds, 6),
                         "index_records_per_lookup": reader.stats["index_records_read"] / 3,
                         "offset_index_build_records": reader.stats["offset_index_build_records"]})
            assert reader.stats["index_records_read"] == 3
            assert reader.stats["offset_index_build_records"] == 0
            reader.close()
    with (BENCHMARKS / "INDEX_SCALING.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    per_doc = [row["write_seconds"] / row["documents"] for row in rows]
    # A quadratic writer would show a ~8x per-document increase from 500 to 4000.
    assert per_doc[-1] < per_doc[0] * 4, per_doc


def main() -> None:
    tests = [test_duplicate_within_new_shard, test_duplicate_across_resume_and_restart,
             test_duplicate_after_crash_recovery, test_corrupt_catalog_is_rebuilt,
             test_missing_and_truncated_offset_index_are_rebuilt_on_resume,
             test_corrupt_jsonl_index_is_rejected, test_duplicate_id_in_published_index_is_rejected,
             test_large_duplicate_detection_is_not_quadratic, test_large_unique_index_and_scaling]
    passed = failed = 0
    for test in tests:
        try:
            test(); passed += 1; print(f"PASS {test.__name__}")
        except Exception as exc:
            failed += 1; print(f"FAIL {test.__name__}: {exc}")
            import traceback; traceback.print_exc()
    print(f"Results: {passed} passed, {failed} failed")
    if failed: sys.exit(1)


if __name__ == "__main__": main()
