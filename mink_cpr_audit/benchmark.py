"""CPU microbenchmark for the small reference models (not an MI300X estimate)."""
from __future__ import annotations

import csv
import gc
import time
from pathlib import Path

import psutil
import torch

from model import CPRConfig, CausalTransformer, MINKCPR, next_token_loss, parameter_count


def measure(kind: str, length: int, repeats: int = 30) -> dict:
    torch.manual_seed(123)
    model = CausalTransformer(vocab_size=64, d_model=32, layers=3, nhead=4) if kind == "transformer" else MINKCPR(CPRConfig(vocab_size=64, d_model=32, rank=8, levels=4, blocks=3))
    x = torch.randint(0, 64, (16, length))
    process = psutil.Process()
    gc.collect(); before = process.memory_info().rss
    for _ in range(5):
        logits, _ = model(x); next_token_loss(logits, x).backward(); model.zero_grad(set_to_none=True)
    start = time.perf_counter()
    for _ in range(repeats):
        logits, _ = model(x); loss = next_token_loss(logits, x); loss.backward(); model.zero_grad(set_to_none=True)
    seconds = time.perf_counter() - start
    after = process.memory_info().rss
    tokens = repeats * x.numel()
    return {"model": kind, "length": length, "batch": 16, "parameters": parameter_count(model),
            "training_seconds": round(seconds, 5), "tokens_per_second": round(tokens / seconds, 2),
            "rss_delta_bytes": max(0, after - before),
            "memory_note": "RSS delta; PyTorch CPU allocator may retain memory"}


def main() -> None:
    torch.set_num_threads(1)
    rows = [measure(kind, length) for kind in ("cpr", "transformer") for length in (16, 32, 64, 128)]
    path = Path("benchmark_results.csv")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
