"""Controlled output-representation and exact-document-cache probe.

This is an experiment, not a production cache.  It records Python allocation
effects for a real tokenizer output, and checks that a cache keyed by the full
raw document produces identical IDs and offsets.
"""
from __future__ import annotations

import argparse
import array
import gc
import json
import mmap
import sys
import tempfile
import time
import tracemalloc
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mink_tokenizer.bpe import ByteBPETokenizer
from mink_tokenizer.bpe_fast import FastByteBPETokenizer


def load_fast(path: Path) -> FastByteBPETokenizer:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return FastByteBPETokenizer.from_reference(ByteBPETokenizer.from_dict(payload))


def allocation_probe(build):
    gc.collect(); tracemalloc.start()
    value = build()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return value, {"traced_current": current, "traced_peak": peak}


class ExactLRU:
    """Experimental LRU keyed by the complete raw document (never by a hash)."""
    def __init__(self, budget: int):
        self.budget = budget; self.used = self.hits = self.misses = 0
        self.entries: OrderedDict[bytes, tuple[tuple[int, ...], tuple[tuple[int, int], ...], int]] = OrderedDict()

    def get(self, data: bytes):
        found = self.entries.get(data)
        if found is None: self.misses += 1; return None
        self.hits += 1; self.entries.move_to_end(data); return found[:2]

    def put(self, data: bytes, ids: list[int], offsets: list[tuple[int, int]]) -> None:
        # Serialized-equivalent accounting is deterministic; Python heap peak is
        # measured separately and is the relevant safety signal for this probe.
        cost = len(data) + len(ids) * 2 + len(offsets) * 16
        if cost > self.budget: return
        while self.entries and self.used + cost > self.budget:
            _, (_, _, removed) = self.entries.popitem(last=False); self.used -= removed
        frozen = (tuple(ids), tuple(offsets), cost)
        self.entries[data] = frozen; self.used += cost


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("tokenizer", type=Path); parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True); parser.add_argument("--document-bytes", type=int, default=16384)
    parser.add_argument("--repetitions", type=int, default=64); args = parser.parse_args()
    fast = load_fast(args.tokenizer); data = args.input.read_bytes()[:args.document_bytes]
    encoded = fast.encode_bytes(data); ids, offsets = encoded.ids, encoded.offsets
    result: dict = {"input_document_bytes": len(data), "tokens": len(ids), "max_token_id": max(ids, default=0), "tokenizer_hash": fast.tokenizer_hash(), "representations": {}, "cache": {}}
    result["representations"]["python_list_reference"] = {"logical_bytes": len(ids) * 2, "container_bytes": sys.getsizeof(ids)}
    packed, metrics = allocation_probe(lambda: array.array("H", ids)); result["representations"]["array_uint16"] = {"payload_bytes": len(packed.tobytes()), "container_bytes": sys.getsizeof(packed), **metrics}
    raw, metrics = allocation_probe(lambda: array.array("H", ids).tobytes()); result["representations"]["packed_bytes"] = {"payload_bytes": len(raw), "container_bytes": sys.getsizeof(raw), **metrics}
    with tempfile.TemporaryDirectory() as temp:
        destination = Path(temp) / "ids.bin"; payload = raw
        def mapped_write():
            with destination.open("wb") as handle: handle.truncate(len(payload))
            with destination.open("r+b") as handle:
                with mmap.mmap(handle.fileno(), len(payload), access=mmap.ACCESS_WRITE) as mapped: mapped[:] = payload; mapped.flush()
            return destination.stat().st_size
        written, metrics = allocation_probe(mapped_write); result["representations"]["mmap_persistent_file"] = {"payload_bytes": written, **metrics}
    workload = [bytes(data) for _ in range(args.repetitions)]
    for label, budget in (("disabled", 0), ("exact_lru_1MiB", 1024 * 1024)):
        cache = ExactLRU(budget); observed = []
        gc.collect(); tracemalloc.start(); started = time.perf_counter()
        for document in workload:
            hit = cache.get(document)
            if hit is None:
                candidate = fast.encode_bytes(document); candidate_ids, candidate_offsets = candidate.ids, candidate.offsets; cache.put(document, candidate_ids, candidate_offsets)
            else: candidate_ids, candidate_offsets = hit
            if list(candidate_ids) != ids or list(candidate_offsets) != offsets: raise AssertionError("cache changed tokenizer output")
            observed.append((len(candidate_ids), len(candidate_offsets)))
        current, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
        result["cache"][label] = {"elapsed_seconds": time.perf_counter() - started, "hits": cache.hits, "misses": cache.misses, "entries": len(cache.entries), "serialized_budget_bytes": budget, "serialized_used_bytes": cache.used, "traced_current": current, "traced_peak": peak, "all_outputs_exact": True, "workload_documents": len(workload), "observed_counts": sorted(set(observed))}
    args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__": main()
