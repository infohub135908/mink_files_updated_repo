"""Reproducible native byte-BPE training benchmark.

Every training run executes in a fresh subprocess.  Each configuration is
repeated and the tokenizer/corpus hashes must match, so a throughput number is
only reported for a deterministic result.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path: sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_storage_scalability import peak_rss_bytes as peak_process_bytes  # noqa: E402

MIB = 1024 * 1024


def worker(args) -> dict:
    from mink_tokenizer.training import SyntheticCorpus, TrainingConfig, train_byte_bpe
    corpus = SyntheticCorpus(document_count=args.documents, document_bytes=args.doc_bytes,
                             seed=args.seed, corpus_id=f"synthetic-benchmark-{args.documents}x{args.doc_bytes}")
    run = train_byte_bpe(corpus, TrainingConfig(vocab_size=args.vocab_size, implementation=args.implementation))
    sample = b"system memory process token network " * 32
    sample_ids = run.tokenizer.encode_bytes(sample).ids
    peak_bytes, peak_source = peak_process_bytes()
    return {"implementation": args.implementation, "vocab_size": args.vocab_size,
            "documents": run.documents, "source_bytes": run.source_bytes,
            "doc_bytes": args.doc_bytes, "seconds": run.seconds,
            "bytes_per_second": run.source_bytes / run.seconds if run.seconds else 0,
            "merges": len(run.tokenizer.merges), "tokenizer_sha256": run.tokenizer_hash,
            "corpus_fingerprint": run.corpus_fingerprint,
            "sample_ids_sha256": hashlib.sha256(json.dumps(sample_ids).encode("utf-8")).hexdigest(),
            "peak_process_bytes": peak_bytes, "peak_process_source": peak_source}


def run_worker(args) -> int:
    print(json.dumps(worker(args)), flush=True)
    return 0


def spawn(total_bytes: int, doc_bytes: int, vocab_size: int, implementation: str,
          seed: int, timeout: float) -> tuple[dict, float]:
    documents = max(1, (total_bytes + doc_bytes - 1) // doc_bytes)
    command = [sys.executable, str(Path(__file__).resolve()), "--worker",
               "--bytes", str(total_bytes), "--doc-bytes", str(doc_bytes),
               "--documents", str(documents), "--vocab-size", str(vocab_size),
               "--implementation", implementation, "--seed", str(seed)]
    started = time.perf_counter()
    completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    wall = time.perf_counter() - started
    if completed.returncode != 0:
        raise RuntimeError(f"{implementation} worker failed ({completed.returncode}):\n{completed.stderr[-4000:]}")
    lines = [line for line in completed.stdout.splitlines() if line.strip().startswith("{")]
    if not lines: raise RuntimeError(f"worker produced no JSON: {completed.stdout!r} {completed.stderr[-1000:]!r}")
    result = json.loads(lines[-1]); result["process_wall_seconds"] = wall
    return result, wall


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes-mib", default="1,4")
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--doc-bytes", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--implementations", default="incremental")
    parser.add_argument("--include-reference", action="store_true",
                        help="also benchmark the reference trainer on the smallest size")
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks" / "mission_b" / "BPE_TRAINING_SCALABILITY.csv")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--bytes", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--documents", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--implementation", default="incremental", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker: sys.exit(run_worker(args))
    sizes = [float(value) for value in args.sizes_mib.split(",") if value.strip()]
    implementations = [value.strip() for value in args.implementations.split(",") if value.strip()]
    jobs = [(size, implementation) for size in sizes for implementation in implementations]
    if args.include_reference and "reference" not in implementations:
        jobs.append((min(sizes), "reference"))
    rows = []
    for size_mib, implementation in jobs:
        total = int(size_mib * MIB)
        print(f"[{size_mib} MiB {implementation}] training x{args.repeats} ...", flush=True)
        repeats = []
        for repeat in range(args.repeats):
            result, wall = spawn(total, args.doc_bytes, args.vocab_size, implementation, args.seed, args.timeout)
            result |= {"target_mib": size_mib, "repeat": repeat + 1, "process_wall_seconds": wall}
            repeats.append(result)
            print(f"  repeat {repeat + 1}: {result['seconds']:.2f}s train, {result['bytes_per_second'] / MIB:.3f} MiB/s, peak {result['peak_process_bytes'] / MIB:.1f} MiB", flush=True)
        hashes = {row["tokenizer_sha256"] for row in repeats}
        fingerprints = {row["corpus_fingerprint"] for row in repeats}
        if len(hashes) != 1 or len(fingerprints) != 1:
            raise RuntimeError(f"non-deterministic training for {size_mib} MiB {implementation}: {hashes} {fingerprints}")
        rows.extend(repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(f"WROTE {args.output} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
