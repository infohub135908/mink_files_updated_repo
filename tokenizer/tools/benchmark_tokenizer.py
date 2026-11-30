"""Fair CPU benchmark over the MINK-authored synthetic fixture categories."""
from __future__ import annotations
import argparse, csv, statistics, sys, time, tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "corpus" / "fixtures"))
from fixture_loader import fixture_documents, fixture_hash, load_fixture_records
from mink_tokenizer import ByteBPETokenizer, ByteUnigramTokenizer, MINKHBTTokenizer


def median_seconds(callable_, repeats: int = 5) -> float:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns(); callable_(); samples.append((time.perf_counter_ns() - start) / 1e9)
    return statistics.median(samples)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=12)
    args = parser.parse_args()
    candidates = {"byte_bpe": ByteBPETokenizer, "byte_unigram": ByteUnigramTokenizer, "mink_hbt": MINKHBTTokenizer}
    records = load_fixture_records(); rows = []
    for name, cls in candidates.items():
        tracemalloc.start(); trained_at = time.perf_counter(); tokenizer = cls.train(fixture_documents(args.repetitions), args.vocab_size)
        train_seconds = time.perf_counter() - trained_at; _, train_peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
        for record in records:
            text = record["text"]; raw = text.encode("utf-8"); encoded = tokenizer.encode(text)
            tracemalloc.start(); tokenizer.encode(text); _, encode_peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
            tracemalloc.start(); tokenizer.decode(encoded.ids); _, decode_peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
            encode_seconds = median_seconds(lambda: tokenizer.encode(text)); decode_seconds = median_seconds(lambda: tokenizer.decode(encoded.ids))
            if tokenizer.decode(encoded.ids) != text: raise RuntimeError("reconstruction failure")
            rows.append({"run_id": f"synthetic-{name}-{args.vocab_size}", "candidate": name, "corpus_status": "SYNTHETIC_FIXTURE_ONLY", "fixture_hash": fixture_hash(), "category": record["category"], "requested_vocab_size": args.vocab_size, "actual_vocab_size": tokenizer.vocab_size, "raw_bytes": len(raw), "characters": len(text), "tokens": len(encoded.ids), "tokens_per_byte": len(encoded.ids) / len(raw), "bytes_per_token": len(raw) / len(encoded.ids), "encode_seconds_median": encode_seconds, "decode_seconds_median": decode_seconds, "encode_bytes_per_second": len(raw) / encode_seconds, "decode_bytes_per_second": len(raw) / decode_seconds, "encode_peak_bytes": encode_peak, "decode_peak_bytes": decode_peak, "training_seconds": train_seconds, "training_peak_bytes": train_peak, "reconstruction": "PASS", "tokenizer_hash": tokenizer.tokenizer_hash()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(f"WROTE {len(rows)} synthetic-fixture benchmark rows to {args.output}")


if __name__ == "__main__": main()
