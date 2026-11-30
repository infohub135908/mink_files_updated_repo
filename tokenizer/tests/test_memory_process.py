"""Real-process memory and random-access scaling for storage v3.

Runs the benchmark harness in fresh subprocesses and asserts on operating
system peak working set, not ``tracemalloc`` alone.
"""
from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "benchmark_storage_scalability.py"
MIB = 1024 * 1024


def _run(sizes: str, doc_bytes: int = 4096, lookups: int = 100) -> list[dict]:
    with tempfile.TemporaryDirectory() as temp:
        output = Path(temp) / "memory.csv"
        completed = subprocess.run(
            [sys.executable, str(TOOL), "--sizes", sizes, "--doc-bytes", str(doc_bytes),
             "--commit-every", "8", "--lookups", str(lookups), "--output", str(output)],
            capture_output=True, text=True, timeout=600)
        assert completed.returncode == 0, completed.stderr[-4000:]
        with output.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))


def test_bounded_process_memory_and_constant_lookup() -> None:
    rows = _run("2,8", doc_bytes=4096, lookups=100)
    assert len(rows) == 8, rows
    by_key = {(int(row["target_mib"]), row["phase"]): row for row in rows}
    for row in rows:
        assert row["peak_process_source"] in ("peak_wset", "ru_maxrss"), row
        assert int(row["peak_process_bytes"]) > 0
        assert int(row["peak_process_bytes"]) < 256 * MIB, row
    for size in (2, 8):
        write = by_key[(size, "write")]
        assert int(write["documents"]) == size * MIB // 4096
        assert int(write["source_bytes"]) == size * MIB
        assert int(write["shard_disk_bytes"]) >= size * MIB
        iterate = by_key[(size, "iterate")]
        assert iterate["sample_decode_ok"] == "True"
        lookup = by_key[(size, "lookup")]
        assert int(lookup["checked"]) == int(lookup["lookups"]) == 100
        # The cold lookup includes verification; the warm lookups are indexed.
        assert int(lookup["cold_verify_calls"]) == 1
        assert int(lookup["cold_verify_file_bytes_hashed"]) > 0
        assert int(lookup["cold_verify_index_records"]) == int(write["documents"])
        assert int(lookup["cold_index_records_read"]) == 1
        assert int(lookup["cold_offset_records_read"]) == 1
        assert int(lookup["verify_calls"]) == 0
        assert int(lookup["warm_lookups"]) == 99
        assert int(lookup["index_records_read"]) == 99
        assert int(lookup["offset_records_read"]) == 99
        assert int(lookup["offset_index_build_records"]) == 0
    small = int(by_key[(2, "verify")]["peak_process_bytes"])
    large = int(by_key[(8, "verify")]["peak_process_bytes"])
    # A fourfold shard must not multiply verification memory.
    assert large < small * 2 + 32 * MIB, (small, large)
    small_iter = int(by_key[(2, "iterate")]["peak_process_bytes"])
    large_iter = int(by_key[(8, "iterate")]["peak_process_bytes"])
    assert large_iter < small_iter * 2 + 32 * MIB, (small_iter, large_iter)


def test_lookup_reads_one_index_record_per_document() -> None:
    rows = _run("4", doc_bytes=2048, lookups=50)
    lookup = next(row for row in rows if row["phase"] == "lookup")
    assert int(lookup["checked"]) == int(lookup["lookups"]) == 50
    assert int(lookup["cold_index_records_read"]) == 1
    assert int(lookup["cold_offset_records_read"]) == 1
    assert int(lookup["warm_lookups"]) == 49
    assert int(lookup["index_records_read"]) == 49
    assert int(lookup["offset_records_read"]) == 49
    assert int(lookup["offset_index_build_records"]) == 0
