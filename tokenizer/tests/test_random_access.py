"""A.2.3: O(1) ordinal lookup, corruption handling, and lookup benchmarks."""
from __future__ import annotations

import csv
import random
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from support import (ROOT, build_tokenizer, make_documents, rebuild_offset_index,
                     reseal, write_shard)
from mink_tokenizer.streaming import (TokenShardReader, TokenShardWriter,
                                      _OFFSET_RECORD)
from mink_tokenizer.storage import CorruptShardError

BENCHMARKS = ROOT / "benchmarks" / "mission_a2"


def _copy_shard(root: Path, source: str, target: str) -> Path:
    shutil.copytree(root / source, root / target)
    return root / target


def test_first_middle_last_and_random():
    tokenizer = build_tokenizer(); documents = make_documents(300, seed=211, min_size=0, max_size=512)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp); write_shard(root, "random", tokenizer, documents)
        reader = TokenShardReader(root, "random", tokenizer); reader.verify()
        assert reader.stats["verify_calls"] == 1
        assert reader.stats["verify_file_bytes_hashed"] > 0
        assert reader.stats["verify_index_records"] == len(documents)
        reader.reset_stats()
        rng = random.Random(5)
        ordinals = [0, 299, 150] + [rng.randrange(300) for _ in range(100)]
        for ordinal in ordinals:
            row, ids, offsets = reader.get_document(ordinal)
            assert row["ordinal"] == ordinal
            assert ids == tokenizer.encode_bytes(documents[ordinal].data).ids
        assert reader.stats["index_records_read"] == len(ordinals)
        assert reader.stats["offset_records_read"] == len(ordinals)
        for bad in (-1, 300, 301):
            try: reader.get_document(bad)
            except IndexError: pass
            else: raise AssertionError(f"out-of-range ordinal {bad} was accepted")
        reader.close()


def test_cold_lookup_verifies_once_then_warm_lookup_is_indexed():
    """The first read on a new reader verifies the whole shard; later reads do not."""
    tokenizer = build_tokenizer(); documents = make_documents(120, seed=229, min_size=1, max_size=96)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp); write_shard(root, "cold-warm", tokenizer, documents)
        reader = TokenShardReader(root, "cold-warm", tokenizer)
        assert reader.verified is False
        assert reader.stats["verify_calls"] == 0
        row, ids, offsets = reader.get_document(0)
        assert row["ordinal"] == 0
        assert reader.verified is True
        # The cold lookup included a complete verification pass.
        assert reader.stats["verify_calls"] == 1
        assert reader.stats["verify_file_bytes_hashed"] > 0
        assert reader.stats["verify_index_records"] == len(documents)
        assert reader.stats["verify_offset_records"] == len(documents)
        # ...and exactly one indexed metadata read for the requested document.
        assert reader.stats["offset_records_read"] == 1
        assert reader.stats["index_records_read"] == 1
        reader.reset_stats()
        for ordinal in (1, 50, 119):
            assert reader.get_document(ordinal)[0]["ordinal"] == ordinal
        # Warm lookups perform no hashing and no full-index scan.
        assert reader.stats["verify_calls"] == 0
        assert reader.stats["verify_file_bytes_hashed"] == 0
        assert reader.stats["verify_index_records"] == 0
        assert reader.stats["offset_records_read"] == 3
        assert reader.stats["index_records_read"] == 3
        # An explicit verify() always re-verifies; the lazy path is what is cached.
        reader.verify()
        assert reader.stats["verify_calls"] == 1
        reader.close()


def test_empty_shard():
    tokenizer = build_tokenizer()
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp); write_shard(root, "empty", tokenizer, [])
        reader = TokenShardReader(root, "empty", tokenizer); reader.verify()
        assert reader.manifest["documents"] == 0
        try: reader.get_document(0)
        except IndexError: pass
        else: raise AssertionError("empty shard accepted ordinal 0")
        assert (root / "empty" / "index.off").stat().st_size == 0
        reader.close()


def test_corrupt_offset_index_and_records():
    tokenizer = build_tokenizer(); documents = make_documents(20, seed=223)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp); write_shard(root, "base", tokenizer, documents)
        # Corrupt one offset record's ids_byte_start.
        corrupt = _copy_shard(root, "base", "corrupt-offset")
        path = corrupt / "index.off"; data = bytearray(path.read_bytes())
        struct.pack_into("<Q", data, 8, 999_999)
        path.write_bytes(bytes(data)); reseal(corrupt)
        try: TokenShardReader(root, "corrupt-offset", tokenizer).verify()
        except CorruptShardError: pass
        else: raise AssertionError("corrupt offset record was accepted")
        # Corrupt one JSONL record's token_count.
        corrupt = _copy_shard(root, "base", "corrupt-record")
        path = corrupt / "index.jsonl"; lines = path.read_bytes().splitlines(keepends=True)
        lines[5] = lines[5].replace(b'"token_count":', b'"token_count":9', 1)
        path.write_bytes(b"".join(lines)); reseal(corrupt)
        try: TokenShardReader(root, "corrupt-record", tokenizer).verify()
        except (CorruptShardError, ValueError): pass
        else: raise AssertionError("corrupt JSONL record was accepted")
        # Truncate index.off.
        corrupt = _copy_shard(root, "base", "truncated-offset")
        path = corrupt / "index.off"; path.write_bytes(path.read_bytes()[:-7]); reseal(corrupt)
        try: TokenShardReader(root, "truncated-offset", tokenizer).verify()
        except CorruptShardError: pass
        else: raise AssertionError("truncated index.off was accepted")


def test_rebuilt_offset_index_after_recovery():
    tokenizer = build_tokenizer(); documents = make_documents(40, seed=227)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp); write_shard(root, "base", tokenizer, documents)
        copy = _copy_shard(root, "base", "rebuilt")
        (copy / "index.off").unlink(); rebuild_offset_index(copy); reseal(copy)
        reader = TokenShardReader(root, "rebuilt", tokenizer); reader.verify()
        assert reader.get_document(17)[0]["ordinal"] == 17
        reader.close()


def test_lookup_benchmark():
    tokenizer = build_tokenizer(); BENCHMARKS.mkdir(parents=True, exist_ok=True); rows = []
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for count in (500, 2000, 8000):
            documents = make_documents(count, seed=300 + count, min_size=1, max_size=128)
            write_shard(root, f"lookup-{count}", tokenizer, documents, commit_every_documents=200)
            reader = TokenShardReader(root, f"lookup-{count}", tokenizer); reader.verify()
            rng = random.Random(19); ordinals = [0, count // 2, count - 1] + [rng.randrange(count) for _ in range(100)]
            reader.reset_stats(); started = time.perf_counter()
            for ordinal in ordinals: reader.get_document(ordinal)
            elapsed = time.perf_counter() - started
            rows.append({"documents": count, "lookups": len(ordinals),
                         "seconds": round(elapsed, 6), "lookups_per_second": round(len(ordinals) / elapsed, 2),
                         "mean_microseconds": round(elapsed / len(ordinals) * 1e6, 2),
                         "index_records_read": reader.stats["index_records_read"],
                         "offset_records_read": reader.stats["offset_records_read"],
                         "index_records_per_lookup": reader.stats["index_records_read"] / len(ordinals)})
            assert reader.stats["index_records_read"] == len(ordinals)
            reader.close()
    with (BENCHMARKS / "RANDOM_ACCESS_SCALING.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main() -> None:
    tests = [test_first_middle_last_and_random, test_cold_lookup_verifies_once_then_warm_lookup_is_indexed,
             test_empty_shard, test_corrupt_offset_index_and_records,
             test_rebuilt_offset_index_after_recovery, test_lookup_benchmark]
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
