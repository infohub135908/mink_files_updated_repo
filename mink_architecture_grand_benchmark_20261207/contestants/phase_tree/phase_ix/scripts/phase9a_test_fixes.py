"""Phase IX-A Step 2: Controlled Single-Factor Tests of Distractor-Resistant Fixes.

Tests isolated refinements against Phase VIII PRAXIS and GQA control on:
  1. distractor_heavy (records=6, distractors=20, distance=20)
  2. distractor_32    (records=4, distractors=32, distance=16)
  3. distractor_64    (records=4, distractors=64, distance=16)
  4. Non-regression on delayed_copy, assoc, collision, and MINK-tokenized LM.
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

ROOT = Path(__file__).resolve().parents[2]
PIX = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline.gqa_model import GQAConfig, GQATransformer
from src.baseline.retrieval_tasks import answer_accuracy, answer_loss, unique_associative
from src.model.config import PRAXISConfig, praxis_tiny_config
from src.model.praxis_model import PRAXISModel, next_token_loss, parameter_count
from src.utilities.tokenizer_adapter import MINKTokenizerAdapter, load_mink_technical_texts
from phase_ix.src.csv_utils import write_csv_incremental
from phase_ix.src.praxis_v2 import KRAMBlockV2, PRAXISV2Config, PRAXISV2Model


def make_variant(variant: str, vocab: int = 64, d_model: int = 32, ffn_base: int = 43):
    if variant == "gqa":
        return GQATransformer(GQAConfig(vocab_size=vocab, d_model=d_model, layers=4, query_heads=4, kv_heads=1, ffn_hidden=64 if d_model == 32 else 128, max_context=256, backend="math"))
    if variant == "praxis_v1":
        c = praxis_tiny_config(vocab_size=vocab, max_context=256)
        if d_model == 64:
            c = PRAXISConfig(vocab_size=vocab, d_model=64, layers=4, query_heads=4, kv_heads=1, ffn_hidden=98, ffn_hidden_shared=104, ctx_rank=24, chunk_size=16, max_context=256)
        return PRAXISModel(c)
    ffn = ffn_base if d_model == 32 else 96
    ffn_sh = (ffn_base + 3) if d_model == 32 else 102
    r = 16 if d_model == 32 else 24
    if variant == "v2_kram0_onorm_only":
        return PRAXISV2Model(PRAXISV2Config(vocab_size=vocab, d_model=d_model, layers=4, query_heads=4, kv_heads=1, ffn_hidden=ffn, ffn_hidden_shared=ffn_sh, ctx_rank=r, chunk_size=16, max_context=256, schedule=("kram", "anchor_kv", "anchor_shared", "kram"), use_kram_onorm=True, use_kram_out_gate=False, kram_residual_scale_init=0.25))
    if variant == "v2_kram0_onorm_gate":
        return PRAXISV2Model(PRAXISV2Config(vocab_size=vocab, d_model=d_model, layers=4, query_heads=4, kv_heads=1, ffn_hidden=ffn, ffn_hidden_shared=ffn_sh, ctx_rank=r, chunk_size=16, max_context=256, schedule=("kram", "anchor_kv", "anchor_shared", "kram"), use_kram_onorm=True, use_kram_out_gate=True, kram_out_gate_bias=0.0, kram_residual_scale_init=0.25))
    if variant == "v2_anchor0":
        return PRAXISV2Model(PRAXISV2Config(vocab_size=vocab, d_model=d_model, layers=4, query_heads=4, kv_heads=1, ffn_hidden=ffn, ffn_hidden_shared=ffn_sh, ctx_rank=r, chunk_size=16, max_context=256, schedule=("anchor_kv", "anchor_shared", "kram", "kram"), use_kram_onorm=True, use_kram_out_gate=True, kram_out_gate_bias=0.0, kram_residual_scale_init=0.25))
    if variant == "v2_anchor0_interleaved":
        return PRAXISV2Model(PRAXISV2Config(vocab_size=vocab, d_model=d_model, layers=4, query_heads=4, kv_heads=1, ffn_hidden=ffn, ffn_hidden_shared=ffn_sh, ctx_rank=r, chunk_size=16, max_context=256, schedule=("anchor_kv", "kram", "anchor_shared", "kram"), use_kram_onorm=True, use_kram_out_gate=True, kram_out_gate_bias=0.0, kram_residual_scale_init=0.25))
    raise ValueError(variant)


@torch.no_grad()
def measure_v2_diag(model, b_data) -> dict:
    if not isinstance(model, PRAXISV2Model):
        return {}
    h = model.embedding(b_data.tokens)
    shared_kv = None
    v_anchor0 = None
    blk0_delta = 0.0
    kram_ratios = []
    kram_snorms = []
    for idx, blk in enumerate(model.blocks):
        if isinstance(blk, KRAMBlockV2):
            h_next, st = blk(h)
            dr = float(((h_next - h).norm(dim=-1) / (h.norm(dim=-1) + 1e-8)).mean())
            sn = float(st.matrix_state.norm(dim=(-2, -1)).mean())
            kram_ratios.append(dr)
            kram_snorms.append(sn)
        else:
            h_next, shared_kv, v_anchor0, _ = blk(h, shared_kv=shared_kv, v_anchor0=v_anchor0)
            dr = float(((h_next - h).norm(dim=-1) / (h.norm(dim=-1) + 1e-8)).mean())
        if idx == 0:
            blk0_delta = dr
        h = h_next
    return {
        "blk0_delta_ratio": round(blk0_delta, 4),
        "mean_kram_delta_ratio": round(sum(kram_ratios) / max(len(kram_ratios), 1), 4),
        "mean_kram_state_norm": round(sum(kram_snorms) / max(len(kram_snorms), 1), 4),
    }


def run_retrieval(variant: str, task_label: str, rec: int, dist: int, qd: int, steps: int, seed: int, collision: bool = False) -> dict:
    torch.set_num_threads(2)
    random.seed(seed)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    m = make_variant(variant, vocab=64, d_model=32)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
    t0 = time.perf_counter()
    m.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        b = unique_associative(12, rec, dist, qd, 64, g, collision=collision)
        loss = answer_loss(m(b.tokens), b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    elapsed = time.perf_counter() - t0
    m.eval()
    eg = torch.Generator().manual_seed(980000 + seed)
    ebs = [unique_associative(12, rec, dist, qd, 64, eg, collision=collision) for _ in range(16)]
    with torch.no_grad():
        accs = [answer_accuracy(m(eb.tokens), eb) for eb in ebs]
        diag = measure_v2_diag(m, ebs[0])
    row = {
        "variant": variant,
        "task": task_label,
        "seed": seed,
        "params": parameter_count(m),
        "steps": steps,
        "seconds": round(elapsed, 2),
        "eval_acc": round(sum(accs) / len(accs), 4),
        **diag,
    }
    del m, opt
    gc.collect()
    return row


def run_lm_check(variant: str, seed: int, train_ids: torch.Tensor, val_ids: torch.Tensor) -> dict:
    torch.set_num_threads(2)
    random.seed(seed)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    m = make_variant(variant, vocab=512, d_model=64)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
    t0 = time.perf_counter()
    m.train()
    for _ in range(300):
        opt.zero_grad(set_to_none=True)
        starts = torch.randint(0, len(train_ids) - 64, (8,), generator=g)
        bx = torch.stack([train_ids[int(i) : int(i) + 64] for i in starts])
        loss = next_token_loss(m(bx), bx)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    elapsed = time.perf_counter() - t0
    m.eval()
    vg = torch.Generator().manual_seed(777777)
    with torch.no_grad():
        vls = []
        for _ in range(8):
            starts = torch.randint(0, len(val_ids) - 64, (8,), generator=vg)
            vx = torch.stack([val_ids[int(i) : int(i) + 64] for i in starts])
            vls.append(float(next_token_loss(m(vx), vx)))
    row = {
        "variant": variant,
        "task": "mink_tech_lm",
        "seed": seed,
        "params": parameter_count(m),
        "steps": 300,
        "seconds": round(elapsed, 2),
        "eval_acc": round(sum(vls) / len(vls), 4),  # val_loss stored in metric column
    }
    del m, opt
    gc.collect()
    return row


def main() -> None:
    out_dir = PIX / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "phase9a_fix_comparison.csv"
    fieldnames = [
        "variant", "task", "seed", "params", "steps", "seconds",
        "eval_acc", "blk0_delta_ratio", "mean_kram_delta_ratio", "mean_kram_state_norm",
    ]
    done = set()
    rows: List[dict] = []
    if out_csv.exists():
        with out_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done.add((row["variant"], row["task"], int(row["seed"])))
                rows.append(row)

    core = ["gqa", "praxis_v1", "v2_anchor0", "v2_anchor0_interleaved"]

    for task_label, rec, dist, qd, steps, coll, seeds, var_list in [
        ("distractor_heavy_20_20", 6, 20, 20, 1400, False, (0, 1, 2), ["gqa", "praxis_v1", "v2_kram0_onorm_gate", "v2_anchor0", "v2_anchor0_interleaved"]),
        ("distractor_32", 4, 32, 16, 1000, False, (0, 1), core),
        ("distractor_64", 4, 64, 16, 1400, False, (0, 1), ["gqa", "praxis_v1", "v2_kram0_onorm_gate", "v2_anchor0", "v2_anchor0_interleaved"]),
        ("assoc_base", 4, 4, 8, 700, False, (0, 1), core),
        ("collision_base", 4, 4, 8, 700, True, (0, 1), core),
    ]:
        for v in var_list:
            for seed in seeds:
                if (v, task_label, seed) in done:
                    continue
                r = run_retrieval(v, task_label, rec, dist, qd, steps, seed, collision=coll)
                rows.append(r)
                write_csv_incremental(out_csv, r, fieldnames, reset=(not out_csv.exists()))
                print(json.dumps(r), flush=True)

    tok = MINKTokenizerAdapter()
    ids = tok.encode(load_mink_technical_texts(max_chars=100_000))
    split = int(0.8 * len(ids))
    train_ids = torch.tensor(ids[:split], dtype=torch.long)
    val_ids = torch.tensor(ids[split:], dtype=torch.long)
    for v in core:
        for seed in (0, 1):
            if (v, "mink_tech_lm", seed) in done:
                continue
            r = run_lm_check(v, seed, train_ids, val_ids)
            rows.append(r)
            write_csv_incremental(out_csv, r, fieldnames, reset=(not out_csv.exists()))
            print(json.dumps(r), flush=True)

    print(f"Saved {len(rows)} rows to {out_csv}", flush=True)


if __name__ == "__main__":
    main()
