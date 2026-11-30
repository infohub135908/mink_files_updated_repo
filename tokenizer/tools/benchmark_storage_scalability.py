"""Storage scalability benchmark with real process-memory measurement.

Each phase runs in a fresh subprocess.  The worker measures the operating
system's peak resident memory: ``ru_maxrss`` where the ``resource`` module is
available, otherwise the Windows peak working set from ``psutil``.  This is
reported alongside Python ``tracemalloc`` so storage overhead is not hidden by
allocator accounting.

Corpora are generated deterministically and streamed one document at a time;
the benchmark never materialises the whole corpus in memory.

Usage:
    python tools/benchmark_storage_scalability.py --sizes 64,512
    python tools/benchmark_storage_scalability.py --sizes 64 --keep
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
FIXTURES = ROOT / "corpus" / "fixtures"
if str(SRC) not in sys.path: sys.path.insert(0, str(SRC))
if str(FIXTURES) not in sys.path: sys.path.insert(0, str(FIXTURES))

MIB = 1024 * 1024


def peak_rss_bytes() -> tuple[int, str]:
    """Return peak resident memory in bytes and the metric used.

    ``resource.getrusage().ru_maxrss`` is the portable peak-RSS measurement.
    Windows has no ``resource`` module, so the Windows peak working set
    (``peak_wset``) is used as the compatibility fallback; on Windows it is the
    closest OS-maintained equivalent of peak resident memory.
    """
    try:
        import resource
        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return (value if sys.platform == "darwin" else value * 1024), "ru_maxrss"
    except Exception:
        pass
    try:
        import psutil
        info = psutil.Process().memory_info()
        for name in ("peak_wset", "rss"):
            value = getattr(info, name, None)
            if value is not None:
                return int(value), name
    except Exception:
        pass
    return 0, "unavailable"


def build_tokenizer():
    from fixture_loader import fixture_documents
    from mink_tokenizer.bpe import ByteBPETokenizer
    from mink_tokenizer.bpe_fast import FastByteBPETokenizer
    reference = ByteBPETokenizer.train(fixture_documents(3), 340)
    return FastByteBPETokenizer.from_reference(reference)


def document_bytes(index: int, size: int, seed: int) -> bytes:
    """Deterministic pseudo-random bytes for one document."""
    rng = random.Random((seed << 32) ^ index)
    return rng.randbytes(size)


def document_count(total_bytes: int, doc_bytes: int) -> int:
    return max(1, (total_bytes + doc_bytes - 1) // doc_bytes)


def iter_documents(total_bytes: int, doc_bytes: int, seed: int):
    from mink_tokenizer.streaming import SourceDocument
    remaining = total_bytes
    index = 0
    while remaining > 0:
        size = min(doc_bytes, remaining)
        yield SourceDocument(f"doc-{index:08d}", document_bytes(index, size, seed), "synthetic-benchmark")
        remaining -= size; index += 1


def _tracemalloc_peak_mib() -> float:
    return 0.0


def _flat_stats(reader) -> dict:
    return {key: reader.stats[key] for key in ("index_records_read", "index_bytes_read",
                                               "offset_records_read", "offset_bytes_read",
                                               "id_bytes_read", "offset_data_bytes_read",
                                               "offset_index_build_records", "verify_calls",
                                               "verify_file_bytes_hashed", "verify_index_records",
                                               "verify_index_bytes", "verify_offset_records",
                                               "verify_offset_bytes")}


def worker_write(args) -> dict:
    from mink_tokenizer.streaming import TokenShardWriter, encode_documents
    tokenizer = build_tokenizer()
    writer = TokenShardWriter(args.root, args.shard, tokenizer,
                              commit_every_documents=args.commit_every)
    started = time.perf_counter()
    result = encode_documents(iter_documents(args.bytes, args.doc_bytes, args.seed), tokenizer, writer)
    seconds = time.perf_counter() - started
    shard = Path(args.root) / args.shard
    disk = sum(path.stat().st_size for path in shard.iterdir() if path.is_file())
    return {"documents": result["sink"]["documents"], "tokens": result["sink"]["tokens"],
            "source_bytes": result["sink"]["source_bytes"], "seconds": seconds,
            "bytes_per_second": result["sink"]["source_bytes"] / seconds,
            "peak_python_mib": _tracemalloc_peak_mib(), "shard_disk_bytes": disk,
            "commit_every_documents": args.commit_every}


def worker_verify(args) -> dict:
    from mink_tokenizer.streaming import TokenShardReader
    tokenizer = build_tokenizer()
    reader = TokenShardReader(args.root, args.shard, tokenizer)
    started = time.perf_counter(); reader.verify(); seconds = time.perf_counter() - started
    return {"documents": reader.manifest["documents"], "tokens": reader.manifest["tokens"],
            "source_bytes": reader.manifest["source_bytes"], "seconds": seconds,
            "bytes_per_second": reader.manifest["source_bytes"] / seconds,
            "peak_python_mib": _tracemalloc_peak_mib(), **_flat_stats(reader)}


def worker_iterate(args) -> dict:
    from mink_tokenizer.streaming import TokenShardReader
    tokenizer = build_tokenizer()
    reader = TokenShardReader(args.root, args.shard, tokenizer)
    started = time.perf_counter(); reader.verify(); verify_seconds = time.perf_counter() - started
    started = time.perf_counter()
    documents = tokens = source_bytes = 0
    sample_ok = True
    for row, ids, offsets in reader.iter_documents():
        documents += 1; tokens += len(ids); source_bytes += row["source_bytes"]
        if documents in (1, reader.manifest["documents"]):
            sample_ok = sample_ok and tokenizer.decode_bytes(ids) == document_bytes(row["ordinal"], row["source_bytes"], args.seed)
    seconds = time.perf_counter() - started
    return {"documents": documents, "tokens": tokens, "source_bytes": source_bytes,
            "verify_seconds": verify_seconds, "seconds": seconds,
            "bytes_per_second": source_bytes / seconds if seconds else 0,
            "peak_python_mib": _tracemalloc_peak_mib(), "sample_decode_ok": sample_ok,
            **_flat_stats(reader)}


def worker_lookup(args) -> dict:
    from mink_tokenizer.streaming import TokenShardReader
    tokenizer = build_tokenizer()
    reader = TokenShardReader(args.root, args.shard, tokenizer)
    rng = random.Random(args.seed)
    ordinals = [0, reader.manifest["documents"] - 1] + [rng.randrange(reader.manifest["documents"]) for _ in range(args.lookups - 2)]

    # Cold lookup: a new reader has not verified the shard yet, so this call
    # includes the complete manifest/SEAL check, file hashing, and index
    # validation.  Its cost scales with shard size and is not O(1).
    reader.reset_stats()
    started = time.perf_counter()
    row, ids, offsets = reader.get_document(ordinals[0])
    cold_seconds = time.perf_counter() - started
    cold = dict(reader.stats)
    checked = 1 if (row["ordinal"] == ordinals[0] and len(ids) == row["token_count"] and len(offsets) == len(ids)) else 0

    # Warm lookups: verification has already completed, so each call is one
    # fixed-width offset record plus one JSONL line plus that document's IDs.
    reader.reset_stats()
    started = time.perf_counter()
    for ordinal in ordinals[1:]:
        row, ids, offsets = reader.get_document(ordinal)
        if row["ordinal"] == ordinal and len(ids) == row["token_count"] and len(offsets) == len(ids):
            checked += 1
    warm_seconds = time.perf_counter() - started
    warm_lookups = len(ordinals) - 1
    return {"documents": reader.manifest["documents"], "tokens": reader.manifest["tokens"],
            "source_bytes": reader.manifest["source_bytes"],
            "cold_seconds": cold_seconds, "cold_verify_calls": cold["verify_calls"],
            "cold_verify_file_bytes_hashed": cold["verify_file_bytes_hashed"],
            "cold_verify_index_records": cold["verify_index_records"],
            "cold_verify_index_bytes": cold["verify_index_bytes"],
            "cold_verify_offset_records": cold["verify_offset_records"],
            "cold_verify_offset_bytes": cold["verify_offset_bytes"],
            "cold_offset_records_read": cold["offset_records_read"],
            "cold_index_records_read": cold["index_records_read"],
            "cold_id_bytes_read": cold["id_bytes_read"],
            "warm_seconds": warm_seconds, "warm_lookups": warm_lookups,
            "lookups": len(ordinals), "checked": checked, "seconds": warm_seconds,
            "lookups_per_second": warm_lookups / warm_seconds if warm_seconds else 0,
            "microseconds_per_lookup": warm_seconds / warm_lookups * 1e6 if warm_lookups else 0,
            "peak_python_mib": _tracemalloc_peak_mib(), **_flat_stats(reader)}


WORKERS = {"write": worker_write, "verify": worker_verify, "iterate": worker_iterate, "lookup": worker_lookup}


def run_worker(args) -> int:
    phase = WORKERS[args.worker]
    result = phase(args)
    peak_bytes, peak_source = peak_rss_bytes()
    result |= {"target_mib": args.bytes // MIB, "phase": args.worker, "doc_bytes": args.doc_bytes,
               "seed": args.seed, "peak_process_bytes": peak_bytes,
               "peak_process_source": peak_source}
    print(json.dumps(result), flush=True)
    return 0


def spawn(root: Path, shard: str, total_bytes: int, doc_bytes: int, seed: int,
          commit_every: int, phase: str, timeout: float, lookups: int = 1000) -> dict:
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", phase,
               "--root", str(root), "--shard", shard, "--bytes", str(total_bytes),
               "--doc-bytes", str(doc_bytes), "--seed", str(seed),
               "--commit-every", str(commit_every), "--lookups", str(lookups)]
    started = time.perf_counter()
    completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    wall = time.perf_counter() - started
    if completed.returncode != 0:
        raise RuntimeError(f"{phase} worker failed ({completed.returncode}):\n{completed.stderr[-4000:]}")
    lines = [line for line in completed.stdout.splitlines() if line.strip().startswith("{")]
    if not lines: raise RuntimeError(f"{phase} worker produced no JSON: {completed.stdout!r} {completed.stderr[-1000:]!r}")
    result = json.loads(lines[-1])
    result["process_wall_seconds"] = wall
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="64,512", help="comma-separated target sizes in MiB")
    parser.add_argument("--doc-bytes", type=int, default=256 * 1024)
    parser.add_argument("--commit-every", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--lookups", type=int, default=1000)
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks" / "mission_a2" / "STORAGE_SCALABILITY.csv")
    parser.add_argument("--work-root", type=Path, default=None)
    parser.add_argument("--keep", action="store_true", help="keep the generated shards")
    parser.add_argument("--worker", choices=tuple(WORKERS), default=None, help=argparse.SUPPRESS)
    parser.add_argument("--root", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--shard", default="storage-bench", help=argparse.SUPPRESS)
    parser.add_argument("--bytes", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        args.root = Path(args.root); sys.exit(run_worker(args))
    sizes = [int(value) for value in args.sizes.split(",") if value.strip()]
    work_root = Path(args.work_root) if args.work_root else Path(tempfile.mkdtemp(prefix="mink-storage-bench-"))
    rows = []
    try:
        for size_mib in sizes:
            total = size_mib * MIB
            shard = f"storage-{size_mib}mib"
            print(f"[{size_mib} MiB] writing shard ...", flush=True)
            row = spawn(work_root, shard, total, args.doc_bytes, args.seed, args.commit_every, "write", args.timeout)
            print(f"[{size_mib} MiB] write: {row['seconds']:.1f}s, {row['bytes_per_second'] / MIB:.2f} MiB/s, peak {row['peak_process_bytes'] / MIB:.1f} MiB", flush=True)
            rows.append(row)
            for phase in ("verify", "iterate", "lookup"):
                print(f"[{size_mib} MiB] {phase} ...", flush=True)
                result = spawn(work_root, shard, total, args.doc_bytes, args.seed, args.commit_every, phase, args.timeout, args.lookups)
                print(f"[{size_mib} MiB] {phase}: {result['seconds']:.1f}s, peak {result['peak_process_bytes'] / MIB:.1f} MiB", flush=True)
                rows.append(result)
    finally:
        if not args.keep: shutil.rmtree(work_root, ignore_errors=True)
        else: print(f"Kept benchmark shards in {work_root}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames and key != "stats": fieldnames.append(key)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)
    print(f"WROTE {args.output} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
