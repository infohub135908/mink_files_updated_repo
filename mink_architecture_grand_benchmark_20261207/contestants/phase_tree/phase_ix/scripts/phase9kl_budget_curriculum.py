"""Phase IX-K & IX-L: Token-Budget Scaling, Repetition Degradation, & Curriculum Experiments.

Evaluates MINK-tokenized technical LM learning efficiency across:
  K1. Token-budget efficiency curves (GQA vs PRAXIS-V1 vs PRAXIS-V2 at matched params & tokens)
  K2. Unique vs repeated corpus degradation (1x, 4x, 16x, 32x repetition)
  L1. Data curriculum & quality sensitivity (uniform_clean, smooth_seq_len, complexity_order, abrupt_switch, noisy_15pct)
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
from src.model.config import PRAXISConfig
from src.model.praxis_model import PRAXISModel, next_token_loss, parameter_count
from src.training.trainer import cosine_lr
from src.utilities.profiling import estimate_gqa_forward_flops_per_token, estimate_praxis_forward_flops_per_token
from src.utilities.tokenizer_adapter import MINKTokenizerAdapter
from phase_ix.scripts.phase9d_language_modeling import build_domain_splits, eval_split
from phase_ix.src.csv_utils import write_csv_incremental
from phase_ix.src.praxis_v2 import PRAXISV2Config, PRAXISV2Model


def build_lm_model(kind: str, max_ctx: int = 256):
    if kind == "gqa":
        c = GQAConfig(vocab_size=512, d_model=64, layers=4, query_heads=4, kv_heads=1, ffn_hidden=128, max_context=max_ctx, backend="math")
        return GQATransformer(c), lambda T: estimate_gqa_forward_flops_per_token(c, T)
    if kind == "praxis_v1":
        c = PRAXISConfig(vocab_size=512, d_model=64, layers=4, query_heads=4, kv_heads=1, ffn_hidden=98, ffn_hidden_shared=104, ctx_rank=24, chunk_size=16, max_context=max_ctx, backend="math")
        return PRAXISModel(c), lambda T: estimate_praxis_forward_flops_per_token(c, T)
    if kind == "praxis_v2":
        c = PRAXISV2Config(vocab_size=512, d_model=64, layers=4, query_heads=4, kv_heads=1, ffn_hidden=96, ffn_hidden_shared=102, ctx_rank=24, chunk_size=16, max_context=max_ctx, backend="math")
        c_ref = PRAXISConfig(vocab_size=512, d_model=64, layers=4, query_heads=4, kv_heads=1, ffn_hidden=96, ffn_hidden_shared=102, ctx_rank=24, chunk_size=16, max_context=max_ctx, backend="math")
        return PRAXISV2Model(c), lambda T: estimate_praxis_forward_flops_per_token(c_ref, T)
    raise ValueError(kind)


def run_budget_and_repetition(data: dict, out_csv: Path) -> List[dict]:
    torch.set_num_threads(4)
    rows: List[dict] = []
    fields_k = ["experiment", "model", "pool_tokens", "effective_epochs", "seed", "total_params", "body_params", "step", "tokens_seen", "tok_per_body_param", "est_gflops", "elapsed_s", "val_in_domain", "val_ood_rust"]
    train_full: torch.Tensor = data["train_ids"]
    seq_len, batch, steps = 64, 8, 600  # 307,200 tokens total
    ckpts = {100, 200, 400, 600}

    # 1. Matched-budget curve on full ~103K train pool
    for kind in ("gqa", "praxis_v1", "praxis_v2"):
        for seed in (0, 1):
            random.seed(seed); torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
            m, flop_fn = build_lm_model(kind)
            fwd_tok = flop_fn(seq_len)
            n_p = parameter_count(m)
            body_p = n_p - 512 * 64
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
            t_el, toks = 0.0, 0
            m.train()
            for step in range(1, steps + 1):
                t0 = time.perf_counter()
                lr = cosine_lr(step - 1, steps, 3e-3, 3e-4, warmup_steps=20)
                for pg in opt.param_groups:
                    pg["lr"] = lr
                opt.zero_grad(set_to_none=True)
                starts = torch.randint(0, len(train_full) - seq_len, (batch,), generator=g)
                bx = torch.stack([train_full[int(i) : int(i) + seq_len] for i in starts])
                loss = next_token_loss(m(bx), bx)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                t_el += time.perf_counter() - t0
                toks += int(bx.numel())
                if step in ckpts:
                    v_id = (eval_split(m, data["val_in_domain"]["go"], seq_len, 1001) + eval_split(m, data["val_in_domain"]["javascript"], seq_len, 1002) + eval_split(m, data["val_in_domain"]["python"], seq_len, 1003)) / 3.0
                    v_ood = eval_split(m, data["val_ood_rust"], seq_len, 1004)
                    r = {
                        "experiment": "budget_scaling",
                        "model": kind,
                        "pool_tokens": len(train_full),
                        "seed": seed,
                        "total_params": n_p,
                        "body_params": body_p,
                        "step": step,
                        "tokens_seen": toks,
                        "tok_per_body_param": round(toks / body_p, 2),
                        "est_gflops": round(3.0 * fwd_tok * toks / 1e9, 3),
                        "elapsed_s": round(t_el, 2),
                        "val_in_domain": round(v_id, 4),
                        "val_ood_rust": round(v_ood, 4),
                    }
                    rows.append(r); write_csv_incremental(out_csv, r, fields_k, reset=(len(rows) == 1)); print(json.dumps(r), flush=True)
            del m, opt; gc.collect()

    # 2. Repetition degradation on PRAXIS-V2 vs GQA across pool sizes (fixed 307,200 tokens trained)
    for pool_sz in (len(train_full), 38400, 9600, 4800):
        sub_pool = train_full[:pool_sz]
        for kind in ("gqa", "praxis_v2"):
            for seed in (0, 1):
                random.seed(seed); torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
                m, flop_fn = build_lm_model(kind)
                opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
                m.train()
                for step in range(1, 501):
                    lr = cosine_lr(step - 1, 500, 3e-3, 3e-4, warmup_steps=20)
                    for pg in opt.param_groups:
                        pg["lr"] = lr
                    opt.zero_grad(set_to_none=True)
                    starts = torch.randint(0, len(sub_pool) - seq_len, (batch,), generator=g)
                    bx = torch.stack([sub_pool[int(i) : int(i) + seq_len] for i in starts])
                    loss = next_token_loss(m(bx), bx); loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                toks = 500 * batch * seq_len
                v_id = (eval_split(m, data["val_in_domain"]["go"], seq_len, 1001) + eval_split(m, data["val_in_domain"]["javascript"], seq_len, 1002) + eval_split(m, data["val_in_domain"]["python"], seq_len, 1003)) / 3.0
                v_ood = eval_split(m, data["val_ood_rust"], seq_len, 1004)
                r = {
                    "experiment": "repetition_degradation",
                    "model": kind,
                    "pool_tokens": pool_sz,
                    "effective_epochs": round(toks / pool_sz, 2),
                    "seed": seed,
                    "tokens_seen": toks,
                    "val_in_domain": round(v_id, 4),
                    "val_ood_rust": round(v_ood, 4),
                }
                rows.append(r); write_csv_incremental(out_csv, r, fields_k, reset=False); print(json.dumps(r), flush=True)
                del m, opt; gc.collect()
    return rows


def run_curriculum_and_quality(data: dict, out_csv: Path) -> List[dict]:
    torch.set_num_threads(4)
    rows: List[dict] = []
    fields_l = ["mode", "model", "seed", "seconds", "val_T64", "val_T128", "val_ood_rust"]
    train_full: torch.Tensor = data["train_ids"]
    toks_per_step = 512  # match constant token budget per step across seq_lens!
    steps = 450

    for mode in ("uniform_T64", "smooth_32_64_128", "abrupt_32_to_128", "noisy_15pct"):
        for kind in ("gqa", "praxis_v2"):
            for seed in (0, 1):
                random.seed(seed); torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
                m, _ = build_lm_model(kind, max_ctx=256)
                opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
                t0 = time.perf_counter()
                m.train()
                for step in range(1, steps + 1):
                    lr = cosine_lr(step - 1, steps, 3e-3, 3e-4, warmup_steps=20)
                    for pg in opt.param_groups:
                        pg["lr"] = lr
                    if mode == "smooth_32_64_128":
                        cur_T = 32 if step <= 150 else (64 if step <= 300 else 128)
                    elif mode == "abrupt_32_to_128":
                        cur_T = 32 if step <= 225 else 128
                    else:
                        cur_T = 64
                    cur_B = toks_per_step // cur_T
                    opt.zero_grad(set_to_none=True)
                    starts = torch.randint(0, len(train_full) - cur_T, (cur_B,), generator=g)
                    bx = torch.stack([train_full[int(i) : int(i) + cur_T] for i in starts])
                    if mode == "noisy_15pct":
                        mask = torch.rand(bx.shape, generator=g) < 0.15
                        noise = torch.randint(0, 512, bx.shape, generator=g)
                        bx = torch.where(mask, noise, bx)
                    loss = next_token_loss(m(bx), bx); loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                elapsed = time.perf_counter() - t0
                v64 = (eval_split(m, data["val_in_domain"]["go"], 64, 1001) + eval_split(m, data["val_in_domain"]["javascript"], 64, 1002) + eval_split(m, data["val_in_domain"]["python"], 64, 1003)) / 3.0
                v128 = (eval_split(m, data["val_in_domain"]["go"], 128, 1001) + eval_split(m, data["val_in_domain"]["javascript"], 128, 1002) + eval_split(m, data["val_in_domain"]["python"], 128, 1003)) / 3.0
                v_ood = eval_split(m, data["val_ood_rust"], 64, 1004)
                r = {
                    "mode": mode,
                    "model": kind,
                    "seed": seed,
                    "seconds": round(elapsed, 2),
                    "val_T64": round(v64, 4),
                    "val_T128": round(v128, 4),
                    "val_ood_rust": round(v_ood, 4),
                }
                rows.append(r); write_csv_incremental(out_csv, r, fields_l, reset=(len(rows) == 1)); print(json.dumps(r), flush=True)
                del m, opt; gc.collect()
    return rows


def main() -> None:
    out_dir = PIX / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = MINKTokenizerAdapter()
    data = build_domain_splits(tok)

    run_budget_and_repetition(data, out_dir / "phase9k_budget_repetition.csv")
    run_curriculum_and_quality(data, out_dir / "phase9l_curriculum_quality.csv")
    print("Saved Phase IX-K and Phase IX-L results", flush=True)


if __name__ == "__main__":
    main()
