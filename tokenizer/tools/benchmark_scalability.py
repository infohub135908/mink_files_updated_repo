"""Single-process reproducible performance comparison for native tokenizer paths."""
from __future__ import annotations
import argparse, csv, hashlib, statistics, sys, time, tracemalloc, uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "corpus" / "fixtures"))
from fixture_loader import fixture_documents
from mink_tokenizer.bpe import ByteBPETokenizer
from mink_tokenizer.bpe_fast import FastByteBPETokenizer
from mink_tokenizer.bpe_train_fast import train_fast
from mink_tokenizer.hybrid import MINKHBTTokenizer
from mink_tokenizer.unigram import ByteUnigramTokenizer
from mink_tokenizer.unigram_fast import FastByteUnigramTokenizer


def timing(operation, repeats: int) -> tuple[float, float, float, float]:
    operation()  # warm-up outside measurement
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns(); operation(); samples.append((time.perf_counter_ns() - start) / 1e9)
    return statistics.median(samples), min(samples), max(samples), statistics.pstdev(samples)


def peak(operation) -> int:
    tracemalloc.start(); operation(); _, value = tracemalloc.get_traced_memory(); tracemalloc.stop(); return value


def documents(data: bytes, chunk: int = 2048) -> list[bytes]:
    return [data[index:index + chunk] for index in range(0, len(data), chunk)]


def row(run_id: str, workload: str, candidate: str, phase: str, data: bytes, token_count: int, seconds: tuple[float, float, float, float], memory: int, vocab: int, note: str = "") -> dict:
    median, minimum, maximum, deviation = seconds
    return {"run_id": run_id, "workload_sha256": hashlib.sha256(data).hexdigest(), "workload_bytes": len(data), "candidate": candidate, "phase": phase, "vocab_size": vocab, "tokens": token_count, "seconds_median": median, "seconds_min": minimum, "seconds_max": maximum, "seconds_stdev": deviation, "bytes_per_second": len(data) / median if median else 0, "tokens_per_second": token_count / median if median else 0, "peak_tracemalloc_bytes": memory, "reconstruction": "PASS", "note": note}


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("input", type=Path); parser.add_argument("--repeats", type=int, default=3); parser.add_argument("--vocab-size", type=int, default=512); parser.add_argument("--output", type=Path, required=True); parser.add_argument("--include-reference-training", action="store_true"); parser.add_argument("--skip-training", action="store_true"); parser.add_argument("--candidates", default="all", help="comma list: bpe_reference,bpe_fast,unigram_reference,unigram_fast,hbt")
    args = parser.parse_args(); data = args.input.read_bytes(); train_docs = fixture_documents(8); run_id = f"scalability-{uuid.uuid4()}"; rows = []
    reference_bpe = ByteBPETokenizer.train(train_docs, args.vocab_size); fast_bpe = FastByteBPETokenizer.from_reference(reference_bpe)
    reference_uni = ByteUnigramTokenizer.train(train_docs, args.vocab_size); fast_uni = FastByteUnigramTokenizer.from_reference(reference_uni)
    hbt = MINKHBTTokenizer.train(train_docs, args.vocab_size)
    aliases = {"bpe_reference": ("byte_bpe_reference", reference_bpe), "bpe_fast": ("byte_bpe_fast", fast_bpe), "unigram_reference": ("byte_unigram_reference", reference_uni), "unigram_fast": ("byte_unigram_fast", fast_uni), "hbt": ("mink_hbt_reference", hbt)}
    selected = aliases.values() if args.candidates == "all" else [aliases[name] for name in args.candidates.split(",")]
    candidates = list(selected)
    for name, tokenizer in candidates:
        encoded = tokenizer.encode_bytes(data); assert tokenizer.decode_bytes(encoded.ids) == data
        runs = timing(lambda: tokenizer.encode_bytes(data), args.repeats); mem = peak(lambda: tokenizer.encode_bytes(data)); rows.append(row(run_id, args.input.name, name, "encode_warm", data, len(encoded.ids), runs, mem, tokenizer.vocab_size))
        runs = timing(lambda: tokenizer.decode_bytes(encoded.ids), args.repeats); mem = peak(lambda: tokenizer.decode_bytes(encoded.ids)); rows.append(row(run_id, args.input.name, name, "decode", data, len(encoded.ids), runs, mem, tokenizer.vocab_size))
    if not args.skip_training:
        training_data = documents(data[:min(len(data), 100_000)])
        fast_runs = timing(lambda: train_fast(ByteBPETokenizer, training_data, args.vocab_size), 1); fast_mem = peak(lambda: train_fast(ByteBPETokenizer, training_data, args.vocab_size)); rows.append(row(run_id, args.input.name, "byte_bpe_incremental", "train", b"".join(training_data), 0, fast_runs, fast_mem, args.vocab_size, "incremental exact-compatible trainer"))
        if args.include_reference_training:
            ref_runs = timing(lambda: ByteBPETokenizer.train(training_data, args.vocab_size), 1); ref_mem = peak(lambda: ByteBPETokenizer.train(training_data, args.vocab_size)); rows.append(row(run_id, args.input.name, "byte_bpe_reference", "train", b"".join(training_data), 0, ref_runs, ref_mem, args.vocab_size, "reference full recount trainer"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    exists = args.output.exists()
    with args.output.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]));
        if not exists: writer.writeheader()
        writer.writerows(rows)
    print(f"WROTE {len(rows)} rows; run_id={run_id}")


if __name__ == "__main__": main()
