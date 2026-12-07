"""Phase VIII Ablation Studies: isolate each architectural component of MINK-PRAXIS."""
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

from src.baseline.retrieval_tasks import answer_accuracy, answer_loss, unique_associative
from src.model.config import PRAXISConfig, praxis_tiny_config
from src.model.praxis_model import PRAXISModel, next_token_loss, parameter_count
from src.utilities.tokenizer_adapter import MINKTokenizerAdapter, load_mink_technical_texts


def make_ablation(variant: str, vocab: int = 64, layers: int = 4) -> PRAXISModel:
    c = praxis_tiny_config(vocab_size=vocab, max_context=256)
    c.layers = layers
    if variant == "full":
        pass
    elif variant == "no_key_ctx":
        c.use_key_ctx = False
    elif variant == "no_delta_rule":
        c.use_delta_rule = False
    elif variant == "no_qk_norm":
        c.use_qk_norm = False
    elif variant == "no_v_res":
        c.use_v_res = False
    elif variant == "with_head_gate":
        c.use_head_gate = True
    elif variant == "only_attention_shared":
        c.schedule = ("anchor_kv", "anchor_shared", "anchor_kv", "anchor_shared")
    elif variant == "only_1_anchor_no_shared":
        c.schedule = ("kram", "anchor_kv", "kram", "kram")
    else:
        raise ValueError(variant)
    return PRAXISModel(c)


def run_ablation_task(variant: str, task: str, seed: int, train_ids=None, val_ids=None) -> dict:
    torch.set_num_threads(4)
    random.seed(seed)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    vocab = 512 if task == "mink_lm" else 64
    layers = 8 if task == "assoc_8L" else 4
    model = make_ablation(variant, vocab=vocab, layers=layers)
    n_params = parameter_count(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

    steps = {"copy": 450, "assoc": 650, "collision": 550, "assoc_8L": 500, "mink_lm": 220}[task]
    batch = 8 if task == "mink_lm" else 12
    seq = 64

    t0 = time.perf_counter()
    model.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        if task == "copy":
            a = torch.randint(4, vocab, (batch, 16), generator=g)
            x = torch.cat((a, a), dim=1)
            loss = next_token_loss(model(x), x)
        elif task in ("assoc", "assoc_8L"):
            b = unique_associative(batch, 4, 4, 8, vocab, g)
            loss = answer_loss(model(b.tokens), b)
        elif task == "collision":
            b = unique_associative(batch, 4, 4, 8, vocab, g, collision=True)
            loss = answer_loss(model(b.tokens), b)
        elif task == "mink_lm":
            starts = torch.randint(0, len(train_ids) - seq, (batch,), generator=g)
            x = torch.stack([train_ids[int(i) : int(i) + seq] for i in starts])
            loss = next_token_loss(model(x), x)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    elapsed = time.perf_counter() - t0

    model.eval()
    eg = torch.Generator().manual_seed(920000 + seed)
    vals = []
    with torch.no_grad():
        for _ in range(12):
            if task == "copy":
                a = torch.randint(4, vocab, (batch, 16), generator=eg)
                x = torch.cat((a, a), dim=1)
                vals.append(float((model(x)[:, 15:-1].argmax(-1) == x[:, 16:]).float().mean()))
            elif task in ("assoc", "assoc_8L"):
                b = unique_associative(batch, 4, 4, 8, vocab, eg)
                vals.append(answer_accuracy(model(b.tokens), b))
            elif task == "collision":
                b = unique_associative(batch, 4, 4, 8, vocab, eg, collision=True)
                vals.append(answer_accuracy(model(b.tokens), b))
            elif task == "mink_lm":
                starts = torch.randint(0, len(val_ids) - seq, (batch,), generator=eg)
                x = torch.stack([val_ids[int(i) : int(i) + seq] for i in starts])
                vals.append(float(next_token_loss(model(x), x)))
    row = {
        "variant": variant,
        "task": task,
        "seed": seed,
        "layers": layers,
        "params": n_params,
        "steps": steps,
        "seconds": round(elapsed, 2),
        "metric_name": "val_loss" if task == "mink_lm" else "eval_acc",
        "metric_value": round(sum(vals) / len(vals), 4),
    }
    del model, opt
    gc.collect()
    return row


def main() -> None:
    out_dir = ROOT / "benchmarks" / "learning_efficiency"
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = MINKTokenizerAdapter()
    ids = tok.encode(load_mink_technical_texts(max_chars=100_000))
    split = int(0.8 * len(ids))
    train_ids = torch.tensor(ids[:split], dtype=torch.long)
    val_ids = torch.tensor(ids[split:], dtype=torch.long)

    rows: List[dict] = []
    # Core 4L ablations across 2 seeds (0, 1)
    variants_4l = [
        "full",
        "no_key_ctx",
        "no_delta_rule",
        "no_qk_norm",
        "with_head_gate",
        "only_attention_shared",
        "only_1_anchor_no_shared",
    ]
    for task in ("copy", "assoc", "collision", "mink_lm"):
        for v in variants_4l:
            for seed in (0, 1):
                r = run_ablation_task(v, task, seed, train_ids=train_ids, val_ids=val_ids)
                rows.append(r)
                print(json.dumps(r), flush=True)

    # 8L Value-Residual ablation (since v_res only activates across >= 2 Anchor-KV macro-blocks!)
    for v in ("full", "no_v_res"):
        for seed in (0, 1):
            r = run_ablation_task(v, "assoc_8L", seed)
            rows.append(r)
            print(json.dumps(r), flush=True)

    out_csv = out_dir / "ablation_results.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} rows to {out_csv}", flush=True)


if __name__ == "__main__":
    main()
