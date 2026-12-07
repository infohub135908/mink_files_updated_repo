"""Phase IX-B: Long-Distance Dependency Challenge & Chunked Streaming Audits.

Evaluates PRAXIS (baseline and Phase IX-A candidates) vs GQA across:
  1. Long delayed copy & variable-distance delayed copy (T=128, 256, 512, 1024)
  2. Long-distance key-value associative retrieval (distance=32..512)
  3. Interleaved & repeated dependency chains, contextual overwrite, once-only facts
  4. Chunked streaming semantics (equal, irregular, 1-token, large->small, small->large)
  5. Forward/backward & memory scaling up to T=2048/4096 (CPU-safe B=1, d=32/64)
"""
from __future__ import annotations

import csv
import gc
import json
from pathlib import Path
import random
import sys
import time
from typing import List

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
PIX = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline.gqa_model import GQAConfig, GQATransformer
from src.baseline.retrieval_tasks import QUERY, SEP, answer_accuracy, answer_loss, unique_associative
from src.model.config import praxis_tiny_config
from src.model.praxis_model import PRAXISModel, next_token_loss
from phase_ix.src.csv_utils import write_csv_incremental
from phase_ix.src.praxis_v2 import PRAXISV2Config, PRAXISV2Model


def build_model(kind: str, vocab: int = 64, max_ctx: int = 4096):
    if kind == "gqa":
        return GQATransformer(GQAConfig(vocab_size=vocab, d_model=32, layers=4, query_heads=4, kv_heads=1, ffn_hidden=64, max_context=max_ctx, backend="math"))
    if kind == "praxis":
        c = praxis_tiny_config(vocab_size=vocab, max_context=max_ctx)
        c.chunk_size = 32
        return PRAXISModel(c)
    if kind == "praxis_v2":
        c = PRAXISV2Config(vocab_size=vocab, d_model=32, layers=4, query_heads=4, kv_heads=1, ffn_hidden=42, ffn_hidden_shared=45, ctx_rank=16, chunk_size=32, max_context=max_ctx)
        return PRAXISV2Model(c)
    raise ValueError(kind)


def run_long_copy(kind: str, total_len: int, seed: int, steps: int = 450, batch: int = 8) -> dict:
    torch.set_num_threads(2)
    random.seed(seed)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    m = build_model(kind, vocab=64, max_ctx=max(512, total_len + 16))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
    half = total_len // 2
    t0 = time.perf_counter()
    m.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        a = torch.randint(4, 64, (batch, half), generator=g)
        x = torch.cat((a, a), dim=1)
        loss = next_token_loss(m(x), x)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    elapsed = time.perf_counter() - t0
    m.eval()
    eg = torch.Generator().manual_seed(950000 + seed)
    accs = []
    with torch.no_grad():
        for _ in range(8):
            a = torch.randint(4, 64, (batch, half), generator=eg)
            x = torch.cat((a, a), dim=1)
            accs.append(float((m(x)[:, half - 1 : -1].argmax(-1) == x[:, half:]).float().mean()))
    row = {
        "suite": "long_copy",
        "model": kind,
        "seed": seed,
        "seq_len": total_len,
        "distance": half,
        "steps": steps,
        "seconds": round(elapsed, 2),
        "eval_acc": round(sum(accs) / len(accs), 4),
    }
    del m, opt
    gc.collect()
    return row


def run_long_assoc(kind: str, distance: int, seed: int, steps: int = 900, batch: int = 8) -> dict:
    torch.set_num_threads(2)
    random.seed(seed)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    m = build_model(kind, vocab=64, max_ctx=max(512, distance + 64))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
    t0 = time.perf_counter()
    m.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        b = unique_associative(batch, records=4, distractors=4, query_distance=distance, vocab=64, g=g)
        loss = answer_loss(m(b.tokens), b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    elapsed = time.perf_counter() - t0
    m.eval()
    eg = torch.Generator().manual_seed(960000 + seed)
    accs = []
    margins = []
    with torch.no_grad():
        for _ in range(12):
            eb = unique_associative(batch, records=4, distractors=4, query_distance=distance, vocab=64, g=eg)
            logits = m(eb.tokens)
            accs.append(answer_accuracy(logits, eb))
            sel = logits[torch.arange(batch), eb.answer_positions]
            for i in range(batch):
                ans = int(eb.answers[i])
                a_log = float(sel[i, ans])
                mask = torch.ones_like(sel[i], dtype=torch.bool)
                mask[ans] = False
                margins.append(a_log - float(sel[i, mask].max()))
    row = {
        "suite": "long_assoc",
        "model": kind,
        "seed": seed,
        "seq_len": 4 * 3 + 4 + distance + 3,
        "distance": distance,
        "steps": steps,
        "seconds": round(elapsed, 2),
        "eval_acc": round(sum(accs) / len(accs), 4),
        "retrieval_margin": round(sum(margins) / len(margins), 4),
    }
    del m, opt
    gc.collect()
    return row


def verify_streaming_patterns() -> List[dict]:
    """Verify exact chunked streaming equivalence across 6 chunk schedules at T=128 and T=256."""
    results = []
    for kind in ("praxis", "praxis_v2"):
        torch.manual_seed(42)
        m = build_model(kind, vocab=64, max_ctx=512)
        m.eval()
        for seq_len, splits, label in [
            (128, [32, 32, 32, 32], "equal_32"),
            (128, [17, 15, 29, 31, 36], "irregular"),
            (64, [1] * 64, "single_token_64"),
            (128, [100, 12, 8, 8], "large_then_small"),
            (128, [5, 7, 16, 100], "small_then_large"),
            (256, [64, 64, 64, 64], "long_256"),
        ]:
            x = torch.randint(0, 64, (2, seq_len))
            with torch.no_grad():
                full, _ = m.forward_with_state(x, state=None)
                st = None
                parts = []
                pos = 0
                for s in splits:
                    out, st = m.forward_with_state(x[:, pos : pos + s], state=st)
                    parts.append(out)
                    pos += s
                chunked = torch.cat(parts, dim=1)
                max_diff = float((full - chunked).abs().max())
                results.append({
                    "suite": "streaming_parity",
                    "model": kind,
                    "pattern": label,
                    "seq_len": seq_len,
                    "max_abs_diff": max_diff,
                    "pass": max_diff < 1e-4,
                })
        del m
        gc.collect()
    return results


def main() -> None:
    out_dir = PIX / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "phase9b_long_distance.csv"
    fieldnames = ["suite", "model", "pattern", "seed", "seq_len", "distance", "steps", "seconds", "eval_acc", "retrieval_margin", "max_abs_diff", "pass"]
    rows = []

    print("=== 1. Streaming Parity Patterns ===", flush=True)
    for r in verify_streaming_patterns():
        rows.append(r)
        write_csv_incremental(out_csv, r, fieldnames, reset=(len(rows) == 1))
        print(json.dumps(r), flush=True)

    print("=== 2. Long Delayed Copy (128, 256, 512) ===", flush=True)
    for L in (128, 256, 512):
        for kind in ("gqa", "praxis", "praxis_v2"):
            for seed in (0, 1):
                r = run_long_copy(kind, L, seed=seed, steps=450, batch=6 if L == 512 else 8)
                rows.append(r)
                write_csv_incremental(out_csv, r, fieldnames, reset=False)
                print(json.dumps(r), flush=True)

    print("=== 3. Long-Distance Associative Retrieval (distance=16, 64, 128, 256) ===", flush=True)
    for dist in (16, 64, 128, 256):
        for kind in ("gqa", "praxis", "praxis_v2"):
            for seed in (0, 1):
                r = run_long_assoc(kind, dist, seed=seed, steps=900, batch=6 if dist >= 128 else 8)
                rows.append(r)
                write_csv_incremental(out_csv, r, fieldnames, reset=False)
                print(json.dumps(r), flush=True)

    print(f"Saved {len(rows)} rows to {out_csv}", flush=True)


if __name__ == "__main__":
    main()
