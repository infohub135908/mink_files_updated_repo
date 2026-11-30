"""Fresh-process timing/allocation/RSS profiler for MINK tokenizer paths."""
from __future__ import annotations
import argparse, ctypes, gc, hashlib, json, os, platform, sys, threading, time, tracemalloc, uuid
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mink_tokenizer.bpe import ByteBPETokenizer
from mink_tokenizer.bpe_fast import FastByteBPETokenizer
from mink_tokenizer.streaming import CallbackSink, SourceDocument, TokenShardWriter, encode_documents


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t), ("PrivateUsage", ctypes.c_size_t)]


def process_memory(process: psutil.Process) -> dict:
    info = process.memory_info(); full = process.memory_full_info(); result = {"rss": info.rss, "vms": info.vms, "private": getattr(full, "private", getattr(full, "uss", None)), "uss": getattr(full, "uss", None)}
    if os.name == "nt":
        counters = PROCESS_MEMORY_COUNTERS_EX(); counters.cb = ctypes.sizeof(counters)
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb): result |= {"working_set": counters.WorkingSetSize, "peak_working_set": counters.PeakWorkingSetSize, "private_usage": counters.PrivateUsage}
    return result


class Monitor:
    def __init__(self, process: psutil.Process): self.process = process; self.maximum = {}; self.stop = threading.Event(); self.thread = threading.Thread(target=self._run, daemon=True)
    def _run(self):
        while not self.stop.is_set():
            for key, value in process_memory(self.process).items():
                if value is not None: self.maximum[key] = max(self.maximum.get(key, 0), value)
            self.stop.wait(0.01)
    def __enter__(self): self.thread.start(); return self
    def __exit__(self, *_): self.stop.set(); self.thread.join()


def load_fast(path: Path) -> FastByteBPETokenizer:
    payload = json.loads(path.read_text(encoding="utf-8")); return FastByteBPETokenizer.from_reference(ByteBPETokenizer.from_dict(payload))


def checkpoint(target: dict, name: str, process: psutil.Process) -> None: target[name] = process_memory(process)


def documents_from_file(path: Path, chunk_size: int):
    with path.open("rb") as handle:
        ordinal = 0
        while data := handle.read(chunk_size):
            yield SourceDocument(str(ordinal), data, "synthetic-file-chunk"); ordinal += 1


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20): digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("tokenizer", type=Path); parser.add_argument("input", type=Path); parser.add_argument("--mode", choices=("timing", "allocation", "process"), required=True); parser.add_argument("--operation", choices=("whole", "stream_callback", "stream_shard"), required=True); parser.add_argument("--chunk-size", type=int, default=65_536); parser.add_argument("--shard-dir", type=Path); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); run_id = f"memory-{uuid.uuid4()}"; process = psutil.Process(); checkpoints = {}; checkpoint(checkpoints, "fresh_process", process)
    tokenizer = load_fast(args.tokenizer); checkpoint(checkpoints, "after_tokenizer_load", process); input_size = args.input.stat().st_size; input_hash = file_hash(args.input); available_ram_start = psutil.virtual_memory().available; allocation_peak = None
    if args.mode == "allocation": tracemalloc.start()
    monitor = Monitor(process) if args.mode == "process" else None
    if monitor: monitor.__enter__()
    start = time.perf_counter()
    try:
        if args.operation == "whole":
            data = args.input.read_bytes(); checkpoint(checkpoints, "after_input_load", process); encoded = tokenizer.encode_bytes(data); checkpoint(checkpoints, "after_encode", process); decoded = tokenizer.decode_bytes(encoded.ids); assert decoded == data; output = {"tokens": len(encoded.ids), "source_bytes": len(data), "output_bytes": len(encoded.ids) * 2, "reconstruction": "PASS"}; del decoded, encoded, data
        else:
            if args.operation == "stream_callback": sink = CallbackSink(lambda *_: None)
            else:
                if args.shard_dir is None: raise ValueError("stream_shard requires --shard-dir")
                sink = TokenShardWriter(args.shard_dir, run_id, tokenizer)
            output = encode_documents(documents_from_file(args.input, args.chunk_size), tokenizer, sink, max_document_bytes=args.chunk_size)
            checkpoint(checkpoints, "after_stream", process)
    finally:
        elapsed = time.perf_counter() - start
        if monitor: monitor.__exit__()
    if args.mode == "allocation": _, allocation_peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
    gc.collect(); checkpoint(checkpoints, "after_gc", process)
    result = {"run_id": run_id, "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "mode": args.mode, "operation": args.operation, "chunk_size": args.chunk_size if args.operation != "whole" else None, "input_path": str(args.input), "input_sha256": input_hash, "input_bytes": input_size, "tokenizer_hash": tokenizer.tokenizer_hash(), "vocab_size": tokenizer.vocab_size, "token_dtype": "uint16_le", "python": sys.version.split()[0], "platform": platform.platform(), "cpu_count": os.cpu_count(), "available_ram_start": available_ram_start, "elapsed_seconds": elapsed, "bytes_per_second": input_size / elapsed if elapsed else 0, "checkpoints": checkpoints, "peak_process_metrics": monitor.maximum if monitor else None, "tracemalloc_peak": allocation_peak, "outcome": output}
    args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8"); print(json.dumps(result))


if __name__ == "__main__": main()
