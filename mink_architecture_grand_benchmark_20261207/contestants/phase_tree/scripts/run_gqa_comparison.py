"""Phase VII Fair Comparison: MINK-PRAXIS vs Untouched GQA Control.

Runs multi-seed (0, 1, 2) parameter-matched, token-matched, FLOP-estimated,
and wall-clock-tracked comparisons across synthetic retrieval tasks and
real MINK-tokenized technical text.
"""
from __future__ import annotations

import csv
import gc
import json
from pathlib import Path
import random
import sys
import time
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline.gqa_model import GQAConfig, GQATransformer
from src.baseline.gqa_model import next_token_loss as gqa_loss
from src.baseline.gqa_model import parameter_count as gqa_params
from src.baseline.retrieval_tasks import (
    answer_accuracy,
    answer_loss,
    code_copy_accuracy,
    code_copy_batch,
    code_copy_loss,
    unique_associative,
)
from src.model.config import PRAXISConfig, praxis_tiny_config
from src.model.praxis_model import PRAXISModel, next_token_loss, parameter_count
from src.utilities.profiling import (
    estimate_gqa_forward_flops_per_token,
    estimate_praxis_forward_flops_per_token,
)
from src.utilities.tokenizer_adapter import MINKTokenizerAdapter, load_mink_technical_texts


def make_pair(kind: str, vocab: int, scale: str = "tiny"):
    if scale == "tiny":
        if kind == "gqa":
            cfg = GQAConfig(
                vocab_size=vocab, d_model=32, layers=4, query_heads=4, kv_heads=1,
                ffn_hidden=64, max_context=256, backend="math"
            )
            return GQATransformer(cfg), estimate_gqa_forward_flops_per_token(cfg, 32)
        cfg = praxis_tiny_config(vocab_size=vocab, max_context=256)
        return PRAXISModel(cfg), estimate_praxis_forward_flops_per_token(cfg, 32)
    # lm64 scale (d=64, V=512, 4 layers)
    if kind == "gqa":
        cfg = GQAConfig(
            vocab_size=vocab, d_model=64, layers=4, query_heads=4, kv_heads=1,
            ffn_hidden=128, max_context=256, backend="math"
        )
        return GQATransformer(cfg), estimate_gqa_forward_flops_per_token(cfg, 64)
    cfg = PRAXISConfig(
        vocab_size=vocab, d_model=64, layers=4, query_heads=4, kv_heads=1,
        ffn_hidden=98, ffn_hidden_shared=104, ctx_rank=24, chunk_size=16,
        max_context=256, backend="math"
    )
    return PRAXISModel(cfg), estimate_praxis_forward_flops_per_token(cfg, 64)


def run_task(kind: str, task: str, seed: int, steps: int, batch: int = 12, lr: float = 3e-3) -> dict:
    torch.set_num_threads(4)
    random.seed(seed)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    vocab = 300 if task == "code_copy" else 64
    model, fwd_flops_tok = make_pair(kind, vocab=vocab, scale="tiny")
    n_params = parameter_count(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    t0 = time.perf_counter()
    tokens_seen = 0
    last_loss = 0.0
    model.train()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        if task == "delayed_copy":
            a = torch.randint(4, vocab, (batch, 16), generator=g)
            x = torch.cat((a, a), dim=1)
            loss = next_token_loss(model(x), x)
            tokens_seen += int(x.numel())
        elif task == "assoc":
            b = unique_associative(batch, 4, 4, 8, vocab, g)
            loss = answer_loss(model(b.tokens), b)
            tokens_seen += int(b.tokens.numel())
        elif task == "distractor_heavy":
            b = unique_associative(batch, 6, 20, 20, vocab, g)
            loss = answer_loss(model(b.tokens), b)
            tokens_seen += int(b.tokens.numel())
        elif task == "collision":
            b = unique_associative(batch, 4, 4, 8, vocab, g, collision=True)
            loss = answer_loss(model(b.tokens), b)
            tokens_seen += int(b.tokens.numel())
        elif task == "code_copy":
            b = code_copy_batch(batch, "path", 24, vocab, seed * 100000 + step)
            loss = code_copy_loss(model(b.tokens), b)
            tokens_seen += int(b.tokens.numel())
        else:
            raise ValueError(task)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.detach())
    elapsed = time.perf_counter() - t0

    model.eval()
    eg = torch.Generator().manual_seed(910000 + seed)
    accs = []
    with torch.no_grad():
        for e in range(16):
            if task == "delayed_copy":
                a = torch.randint(4, vocab, (batch, 16), generator=eg)
                x = torch.cat((a, a), dim=1)
                accs.append(float((model(x)[:, 15:-1].argmax(-1) == x[:, 16:]).float().mean()))
            elif task == "assoc":
                b = unique_associative(batch, 4, 4, 8, vocab, eg)
                accs.append(answer_accuracy(model(b.tokens), b))
            elif task == "distractor_heavy":
                b = unique_associative(batch, 6, 20, 20, vocab, eg)
                accs.append(answer_accuracy(model(b.tokens), b))
            elif task == "collision":
                b = unique_associative(batch, 4, 4, 8, vocab, eg, collision=True)
                accs.append(answer_accuracy(model(b.tokens), b))
            elif task == "code_copy":
                b = code_copy_batch(batch, "path", 24, vocab, 999000 + seed * 100 + e)
                accs.append(code_copy_accuracy(model(b.tokens), b))

    res = {
        "model": kind,
        "task": task,
        "seed": seed,
        "params": n_params,
        "steps": steps,
        "tokens_seen": tokens_seen,
        "est_total_gflops_fwd_bwd": round(3.0 * fwd_flops_tok * tokens_seen / 1e9, 4),
        "seconds": round(elapsed, 3),
        "tok_per_sec": round(tokens_seen / elapsed, 1),
        "final_train_loss": round(last_loss, 4),
        "eval_accuracy": round(sum(accs) / len(accs), 4),
    }
    del model, opt
    gc.collect()
    return res


def run_mink_lm_curve(kind: str, seed: int, train_ids: torch.Tensor, val_ids: torch.Tensor, steps: int = 300) -> List[dict]:
    torch.set_num_threads(4)
    random.seed(seed)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model, fwd_flops_tok = make_pair(kind, vocab=512, scale="lm64")
    n_params = parameter_count(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

    seq_len = 64
    batch = 8
    val_g = torch.Generator().manual_seed(777777)
    val_batches = [
        torch.stack([val_ids[int(i) : int(i) + seq_len] for i in torch.randint(0, len(val_ids) - seq_len, (batch,), generator=val_g)])
        for _ in range(8)
    ]

    def eval_val() -> float:
        model.eval()
        losses = []
        with torch.no_grad():
            for vb in val_batches:
                losses.append(float(next_token_loss(model(vb), vb)))
        model.train()
        return sum(losses) / len(losses)

    rows = []
    tokens_seen = 0
    elapsed = 0.0
    model.train()
    for step in range(1, steps + 1):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        starts = torch.randint(0, len(train_ids) - seq_len, (batch,), generator=g)
        bx = torch.stack([train_ids[int(i) : int(i) + seq_len] for i in starts])
        loss = next_token_loss(model(bx), bx)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        elapsed += time.perf_counter() - t0
        tokens_seen += int(bx.numel())
        if step in (50, 100, 200, 300):
            vl = eval_val()
            row = {
                "model": kind,
                "seed": seed,
                "params": n_params,
                "step": step,
                "tokens_seen": tokens_seen,
                "est_total_gflops_fwd_bwd": round(3.0 * fwd_flops_tok * tokens_seen / 1e9, 4),
                "elapsed_seconds": round(elapsed, 3),
                "train_loss": round(float(loss.detach()), 4),
                "val_loss": round(vl, 4),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    del model, opt
    gc.collect()
    return rows


def main() -> None:
    out_dir = ROOT / "benchmarks" / "gqa_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Synthetic retrieval & copy tasks (3 seeds)
    task_rows: List[dict] = []
    task_specs = [
        ("delayed_copy", 500),
        ("assoc", 700),
        ("distractor_heavy", 700),
        ("collision", 600),
        ("code_copy", 400),
    ]
    for task, steps in task_specs:
        for kind in ("gqa", "praxis"):
            for seed in (0, 1, 2):
                r = run_task(kind, task, seed, steps=steps)
                task_rows.append(r)
                print(json.dumps(r), flush=True)

    task_csv = out_dir / "gqa_vs_praxis_tasks.csv"
    with task_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(task_rows[0].keys()))
        w.writeheader()
        w.writerows(task_rows)

    # 2. Real MINK-tokenized technical language modeling learning curve (3 seeds)
    tok = MINKTokenizerAdapter()
    text = load_mink_technical_texts(max_chars=100_000)
    ids = tok.encode(text)
    split = int(0.8 * len(ids))
    train_ids = torch.tensor(ids[:split], dtype=torch.long)
    val_ids = torch.tensor(ids[split:], dtype=torch.long)
    print(f"MINK technical corpus tokens: total={len(ids)}, train={len(train_ids)}, val={len(val_ids)}", flush=True)

    lm_rows: List[dict] = []
    for kind in ("gqa", "praxis"):
        for seed in (0, 1, 2):
            lm_rows.extend(run_mink_lm_curve(kind, seed, train_ids, val_ids, steps=300))

    lm_csv = out_dir / "gqa_vs_praxis_mink_lm.csv"
    with lm_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lm_rows[0].keys()))
        w.writeheader()
        w.writerows(lm_rows)
    print(f"Saved {task_csv} and {lm_csv}", flush=True)


if __name__ == "__main__":
    main()
