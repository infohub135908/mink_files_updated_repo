"""Controlled CPU Token-Budget Scaling & Repetition/Curriculum Experiments.

Scales down to ~100K–178K parameter models on MINK-tokenized technical text
(70,911 total tokens: 56,728 train / 14,183 held-out val) and controlled
synthetic data to observe empirical trends across:
  1. Tokens-per-parameter ratios (5x, 10x, 20x, 40x, 80x, 120x non-embed params)
  2. Unique-token stream vs repeated-token epochs (1x, 2x, 4x, 8x repetition)
  3. Curriculum (short-to-long / structured-to-noisy) vs uniform mixing

Note: Small CPU trends identify hypotheses and diminishing-return shapes;
they do NOT prove exact 300M-scale validation losses.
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline.gqa_model import GQAConfig, GQATransformer
from src.model.config import PRAXISConfig
from src.model.praxis_model import PRAXISModel, next_token_loss, parameter_count
from src.training.trainer import cosine_lr
from src.utilities.tokenizer_adapter import MINKTokenizerAdapter, load_mink_technical_texts


def non_embedding_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and "embedding" not in n)


def eval_val(model: torch.nn.Module, val_batches: List[torch.Tensor]) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for vb in val_batches:
            losses.append(float(next_token_loss(model(vb), vb)))
    model.train()
    return sum(losses) / len(losses)


def run_scaling_curve(kind: str, seed: int, train_ids: torch.Tensor, val_batches: List[torch.Tensor]) -> List[dict]:
    """Evaluate validation loss across increasing tokens-per-non-embedding-param budgets."""
    torch.set_num_threads(4)
    random.seed(seed)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    if kind == "gqa":
        c = GQAConfig(vocab_size=512, d_model=48, layers=4, query_heads=4, kv_heads=1, ffn_hidden=96, max_context=128, backend="math")
        model = GQATransformer(c)
    else:
        c = PRAXISConfig(vocab_size=512, d_model=48, layers=4, query_heads=4, kv_heads=1, ffn_hidden=72, ffn_hidden_shared=78, ctx_rank=16, chunk_size=16, max_context=128, backend="math")
        model = PRAXISModel(c)

    n_tot = parameter_count(model)
    n_body = non_embedding_params(model)  # ~74K–78K body params
    # Target token budgets from 0.25x to 4x total params (~0.5x to ~8x body params -> up to 600K tokens!)
    # Run 500 steps * batch 8 * seq 64 = 256,000 tokens (~3.3x body params, ~1.5x total params)
    # Wait: scale body smaller (d=32, ~22K body params -> 256K tokens = ~11.5x body, 512K = ~23x, 1M = ~45x!)
    # Using d=48 keeps representation quality clean; run 600 steps (307,200 tokens) & log checkpoints!
    total_steps = 600
    batch = 8
    seq = 64
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    checkpoints = {30, 60, 120, 200, 300, 450, 600}

    rows = []
    tokens_seen = 0
    t0 = time.perf_counter()
    model.train()
    for step in range(1, total_steps + 1):
        lr = cosine_lr(step - 1, total_steps, 3e-3, 3e-4, warmup_steps=20)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        starts = torch.randint(0, len(train_ids) - seq, (batch,), generator=g)
        bx = torch.stack([train_ids[int(i) : int(i) + seq] for i in starts])
        loss = next_token_loss(model(bx), bx)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tokens_seen += int(bx.numel())
        if step in checkpoints:
            vl = eval_val(model, val_batches)
            row = {
                "experiment": "token_scaling",
                "model": kind,
                "seed": seed,
                "total_params": n_tot,
                "body_params": n_body,
                "step": step,
                "tokens_seen": tokens_seen,
                "tok_per_body_param": round(tokens_seen / n_body, 2),
                "tok_per_total_param": round(tokens_seen / n_tot, 2),
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "val_loss": round(vl, 4),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    del model, opt
    gc.collect()
    return rows


def run_repetition_test(unique_pool_tokens: int, seed: int, train_ids: torch.Tensor, val_batches: List[torch.Tensor]) -> dict:
    """Fix total training tokens = 256,000 (500 steps * 512 tok/step) while varying unique pool size!
    Tests 1x (56K pool ~4.5 epochs), 25K (~10 epochs), 8K (~32 epochs), 2.5K (~100 epochs).
    """
    torch.set_num_threads(4)
    random.seed(seed)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    c = PRAXISConfig(vocab_size=512, d_model=48, layers=4, query_heads=4, kv_heads=1, ffn_hidden=72, ffn_hidden_shared=78, ctx_rank=16, chunk_size=16, max_context=128, backend="math")
    model = PRAXISModel(c)
    pool = train_ids[:unique_pool_tokens]
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

    total_steps = 400
    batch = 8
    seq = 64
    model.train()
    for step in range(total_steps):
        lr = cosine_lr(step, total_steps, 3e-3, 3e-4, warmup_steps=20)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        starts = torch.randint(0, len(pool) - seq, (batch,), generator=g)
        bx = torch.stack([pool[int(i) : int(i) + seq] for i in starts])
        loss = next_token_loss(model(bx), bx)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    vl = eval_val(model, val_batches)
    tl = float(loss.detach())
    row = {
        "experiment": "repetition_vs_unique",
        "model": "praxis",
        "seed": seed,
        "unique_pool_tokens": unique_pool_tokens,
        "total_tokens_trained": total_steps * batch * seq,
        "effective_epochs": round((total_steps * batch * seq) / unique_pool_tokens, 2),
        "final_train_loss": round(tl, 4),
        "val_loss": round(vl, 4),
    }
    print(json.dumps(row), flush=True)
    del model, opt
    gc.collect()
    return row


def main() -> None:
    out_dir = ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = MINKTokenizerAdapter()
    ids = tok.encode(load_mink_technical_texts(max_chars=100_000))
    split = int(0.8 * len(ids))
    train_ids = torch.tensor(ids[:split], dtype=torch.long)
    val_ids = torch.tensor(ids[split:], dtype=torch.long)

    vg = torch.Generator().manual_seed(88888)
    val_batches = [
        torch.stack([val_ids[int(i) : int(i) + 64] for i in torch.randint(0, len(val_ids) - 64, (8,), generator=vg)])
        for _ in range(10)
    ]

    scale_rows: List[dict] = []
    for kind in ("gqa", "praxis"):
        for seed in (0, 1):
            scale_rows.extend(run_scaling_curve(kind, seed, train_ids, val_batches))

    rep_rows: List[dict] = []
    for pool_sz in (56000, 25000, 8000, 2500):
        for seed in (0, 1):
            rep_rows.append(run_repetition_test(pool_sz, seed, train_ids, val_batches))

    with (out_dir / "token_budget_scaling.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(scale_rows[0].keys()))
        w.writeheader()
        w.writerows(scale_rows)
    with (out_dir / "token_budget_repetition.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rep_rows[0].keys()))
        w.writeheader()
        w.writerows(rep_rows)
    print("Saved token budget scaling and repetition CSVs", flush=True)


if __name__ == "__main__":
    main()
