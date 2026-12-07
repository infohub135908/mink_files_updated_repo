"""Phase VI-H Memory & Sequence-Length Runtime Profiling (CPU)."""
from __future__ import annotations

import csv
import gc
import json
from pathlib import Path
import sys
import time
import tracemalloc

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline.gqa_model import GQAConfig, GQATransformer, next_token_loss as gqa_loss
from src.model.config import PRAXISConfig
from src.model.praxis_model import PRAXISModel, next_token_loss, parameter_count
from src.utilities.profiling import current_rss_mb, environment_metadata


def profile_config(kind: str, seq_len: int, batch: int = 2, d_model: int = 128, layers: int = 4) -> dict:
    torch.set_num_threads(4)
    gc.collect()
    vocab = 512
    if kind == "gqa":
        c = GQAConfig(vocab_size=vocab, d_model=d_model, layers=layers, query_heads=4, kv_heads=1, ffn_hidden=256, max_context=2048, backend="math")
        m = GQATransformer(c)
        kv_bytes_per_tok = 2 * layers * 1 * (d_model // 4) * 2  # BF16 analytical
        const_state_bytes = 0
    else:
        c = PRAXISConfig(vocab_size=vocab, d_model=d_model, layers=layers, query_heads=4, kv_heads=1, ffn_hidden=200, ffn_hidden_shared=208, ctx_rank=32, chunk_size=32, max_context=2048, backend="math")
        m = PRAXISModel(c)
        kv_bytes_per_tok = 2 * (layers // 4) * 1 * (d_model // 4) * 2
        dh = d_model // 4
        const_state_bytes = (layers // 2) * 4 * dh * dh * 2

    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x = torch.randint(0, vocab, (batch, seq_len))

    # Warmup
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        loss = next_token_loss(m(x), x) if kind == "praxis" else gqa_loss(m(x), x)
        loss.backward()
        opt.step()

    gc.collect()
    tracemalloc.start()
    rss_before = current_rss_mb()

    fwd_times, bwd_times, opt_times = [], [], []
    reps = 5
    for _ in range(reps):
        opt.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        logits = m(x)
        loss = next_token_loss(logits, x) if kind == "praxis" else gqa_loss(logits, x)
        t1 = time.perf_counter()
        loss.backward()
        t2 = time.perf_counter()
        opt.step()
        t3 = time.perf_counter()
        fwd_times.append((t1 - t0) * 1000.0)
        bwd_times.append((t2 - t1) * 1000.0)
        opt_times.append((t3 - t2) * 1000.0)

    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = current_rss_mb()

    fwd_ms = sum(fwd_times) / reps
    bwd_ms = sum(bwd_times) / reps
    opt_ms = sum(opt_times) / reps
    tot_ms = fwd_ms + bwd_ms + opt_ms
    tok_per_s = (batch * seq_len) / (tot_ms / 1000.0)
    row = {
        "model": kind,
        "d_model": d_model,
        "layers": layers,
        "params": parameter_count(m),
        "batch": batch,
        "seq_len": seq_len,
        "fwd_ms": round(fwd_ms, 2),
        "bwd_ms": round(bwd_ms, 2),
        "opt_ms": round(opt_ms, 2),
        "total_step_ms": round(tot_ms, 2),
        "tokens_per_sec": round(tok_per_s, 1),
        "rss_before_mb": round(rss_before, 2),
        "rss_after_mb": round(rss_after, 2),
        "py_tracemalloc_peak_mb": round(peak_py_bytes / (1024 * 1024), 3),
        "analytical_kv_bytes_per_tok_bf16": kv_bytes_per_tok,
        "analytical_const_state_bytes_bf16": const_state_bytes,
    }
    del m, opt, x
    gc.collect()
    return row


def main() -> None:
    out_dir = ROOT / "benchmarks" / "memory_profile"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = environment_metadata()
    (out_dir / "environment_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    rows = []
    for seq_len in (64, 128, 256, 512, 1024):
        for kind in ("gqa", "praxis"):
            r = profile_config(kind, seq_len=seq_len, batch=2, d_model=128, layers=4)
            rows.append(r)
            print(json.dumps(r), flush=True)

    out_csv = out_dir / "scaling_profile.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}", flush=True)


if __name__ == "__main__":
    main()
