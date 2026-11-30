"""Format v1/v2/v3 compatibility, migration, and corruption behavior."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from support import (ROOT, build_tokenizer, downgrade_v3_to_v2, make_documents,
                     rebuild_offset_index, write_shard)
from mink_tokenizer.streaming import (TokenShardReader, migrate_shard_v2_to_v3,
                                      read_shard, _OFFSET_RECORD)
from mink_tokenizer.storage import (CorruptShardError, ExistingShardError,
                                    UnsupportedFormatError, hash_file_streaming,
                                    canonical_json_bytes, atomic_write_bytes,
                                    sha256_bytes)

LEGACY = ROOT / "benchmarks" / "mission_a" / "shards"


def test_legacy_v1_readable():
    shard_id = "memory-c0592245-99a7-4624-bdaf-9e5edd537945"
    if not (LEGACY / f"{shard_id}.manifest.json").exists():
        print("SKIP legacy v1 fixture is not present")
        return
    rows = list(read_shard(LEGACY, shard_id))
    assert len(rows) == 16
    assert rows[0][0]["document_id"] == "0"
    assert len(rows[0][1]) == len(rows[0][2]) == 37794


def test_v2_readable_and_random_access():
    tokenizer = build_tokenizer()
    documents = make_documents(40, seed=7, min_size=1, max_size=512)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        write_shard(root, "v3", tokenizer, documents)
        v2 = downgrade_v3_to_v2(root / "v3", root / "v2")
        reader = TokenShardReader(root, "v2", tokenizer)
        assert reader.version == 2
        reader.verify()
        rows = list(reader.iter_documents())
        assert [row[0]["document_id"] for row in rows] == [doc.document_id for doc in documents]
        assert reader.stats["index_records_read"] == len(documents)
        # The first v2 lookup builds a temporary fixed-width index once.
        reader.reset_stats()
        row, ids, offsets = reader.get_document(20)
        assert row["ordinal"] == 20 and ids == tokenizer.encode_bytes(documents[20].data).ids
        assert reader.stats["offset_index_build_records"] == len(documents)
        reader.reset_stats()
        for ordinal in (0, 39, 10):
            row, ids, offsets = reader.get_document(ordinal)
            assert row["ordinal"] == ordinal
        assert reader.stats["index_records_read"] == 3, reader.stats
        reader.close()
        # Source shard must remain untouched by migration tests.
        assert (root / "v3" / "index.off").exists()


def test_v2_to_v3_migration_preserves_documents_and_source():
    tokenizer = build_tokenizer()
    documents = make_documents(25, seed=11, min_size=0, max_size=300)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp); source_root = root / "source"; destination_root = root / "destination"
        write_shard(source_root, "v3-original", tokenizer, documents)
        downgrade_v3_to_v2(source_root / "v3-original", source_root / "v2")
        source_hashes = {name: hash_file_streaming(source_root / "v2" / name) for name in
                         ("ids.bin", "index.jsonl", "commits.jsonl", "manifest.json", "SEAL")}
        target = migrate_shard_v2_to_v3(source_root, "v2", destination_root, tokenizer=tokenizer)
        assert target == destination_root / "v2"
        migrated = TokenShardReader(destination_root, "v2", tokenizer)
        assert migrated.version == 3
        migrated.verify()
        original = TokenShardReader(source_root, "v2", tokenizer)
        original.verify()
        assert [row[0]["document_id"] for row in original.iter_documents()] == [row[0]["document_id"] for row in migrated.iter_documents()]
        for ordinal in (0, 1, 12, 24):
            a = original.get_document(ordinal); b = migrated.get_document(ordinal)
            assert a[0] == b[0] and a[1] == b[1] and a[2] == b[2]
        assert {name: hash_file_streaming(source_root / "v2" / name) for name in source_hashes} == source_hashes
        try:
            migrate_shard_v2_to_v3(source_root, "v2", destination_root, tokenizer=tokenizer)
        except ExistingShardError:
            pass
        else:
            raise AssertionError("migration overwrote an existing target")


def test_v3_corrupt_offset_index_rejected():
    tokenizer = build_tokenizer()
    documents = make_documents(10, seed=13)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        write_shard(root, "v3", tokenizer, documents)
        path = root / "v3" / "index.off"
        original = path.read_bytes()
        path.write_bytes(original[:-1])
        try: TokenShardReader(root, "v3", tokenizer).verify()
        except CorruptShardError: pass
        else: raise AssertionError("truncated index.off was accepted")
        path.write_bytes(original)
        # A missing index.off must also be rejected rather than silently scanning.
        path.unlink()
        try: TokenShardReader(root, "v3", tokenizer).verify()
        except CorruptShardError: pass
        else: raise AssertionError("missing index.off was accepted")


def test_rebuilt_offset_index_is_equivalent():
    tokenizer = build_tokenizer()
    documents = make_documents(30, seed=17)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        write_shard(root, "v3", tokenizer, documents)
        reader = TokenShardReader(root, "v3", tokenizer); reader.verify()
        expected = [reader.get_document(i) for i in range(5)]
        rebuild_offset_index(root / "v3")
        # index.off is not part of the seal, so verification still succeeds.
        rebuilt = TokenShardReader(root, "v3", tokenizer); rebuilt.verify()
        assert [rebuilt.get_document(i) for i in range(5)] == expected


def test_manifest_missing_file_hash_is_rejected():
    tokenizer = build_tokenizer(); documents = make_documents(8, seed=19)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp); write_shard(root, "v3", tokenizer, documents)
        manifest_path = root / "v3" / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        del manifest["files"]["ids.bin"]
        atomic_write_bytes(manifest_path, canonical_json_bytes(manifest), overwrite=True)
        from support import reseal
        reseal(root / "v3")
        try: TokenShardReader(root, "v3", tokenizer).verify()
        except CorruptShardError: pass
        else: raise AssertionError("manifest with a missing file hash was accepted")


def main() -> None:
    tests = [test_legacy_v1_readable, test_v2_readable_and_random_access,
             test_v2_to_v3_migration_preserves_documents_and_source,
             test_v3_corrupt_offset_index_rejected,
             test_rebuilt_offset_index_is_equivalent, test_manifest_missing_file_hash_is_rejected]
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
