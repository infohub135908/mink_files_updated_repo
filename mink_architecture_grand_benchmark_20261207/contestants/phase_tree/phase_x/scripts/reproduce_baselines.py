"""Phase X-B: Reproducibility Verification, Bug Proof (`ISSUE-05` / `ISSUE-07`), and Fair Baseline Control Suite."""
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
PX = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline.gqa_model import GQAConfig, GQATransformer
from src.baseline.retrieval_tasks import answer_accuracy, answer_loss, unique_associative
from src.model.config import PRAXISConfig, praxis_tiny_config
from src.model.praxis_model import PRAXISModel, next_token_loss, parameter_count
from src.utilities.profiling import estimate_gqa_forward_flops_per_token, estimate_praxis_forward_flops_per_token
from src.utilities.tokenizer_adapter import MINKTokenizerAdapter
from phase_ix.scripts.phase9d_language_modeling import build_domain_splits, eval_split
from phase_ix.src.csv_utils import write_csv_incremental
from phase_ix.src.praxis_v2 import PRAXISV2Config, PRAXISV2Model
from phase_x.src.phase_x_benchmarks import (
    adversarial_distractor_batch,
    de_shortcutted_temporal_override_batch,
    fixed_conditional_batch,
    multihop_graph_batch,
    oracle_solve_kv,
    wilson_interval,
)


def verify_oracles_and_bugs() -> dict:
    """Verify 100% oracle correctness on Phase X generators AND prove ISSUE-05 / ISSUE-07."""
    g = torch.Generator().manual_seed(123)
    checked = 0
    for rec, dec, qd in [(4, 16, 16), (4, 64, 32)]:
        b = adversarial_distractor_batch(8, rec, dec, 4, qd, 160, g)
        for i in range(8):
            pred = oracle_solve_kv(b.tokens[i].tolist(), hop_depth=1)
            assert pred == int(b.answers[i]), f"oracle mismatch on distractor: {pred} vs {int(b.answers[i])}"
            checked += 1

    for hops, ch in [(1, 4), (2, 3), (3, 3), (4, 2)]:
        b = multihop_graph_batch(8, hops=hops, chains=ch, distractors=6, vocab=96, g=g, edge_parity=(0 if hops == 2 else None))
        for i in range(8):
            pred = oracle_solve_kv(b.tokens[i].tolist(), hop_depth=hops)
            assert pred == int(b.answers[i]), f"oracle mismatch on {hops}-hop"
            checked += 1

    bc = fixed_conditional_batch(8, pairs=4, distractors=6, vocab=80, g=g)
    for i in range(8):
        pred = oracle_solve_kv(bc.tokens[i].tolist(), has_cond=True)
        assert pred == int(bc.answers[i])
        checked += 1

    bt = de_shortcutted_temporal_override_batch(8, records=4, distractors=12, vocab=80, g=g)
    for i in range(8):
        pred = oracle_solve_kv(bt.tokens[i].tolist(), hop_depth=1)
        assert pred == int(bt.answers[i])
        checked += 1

    # Prove ISSUE-05: L=8 streaming crash / stale v_anchor0 leak in V1 & V2
    issue05 = {}
    for name, m in [
        ("v1_8L", PRAXISModel(PRAXISConfig(vocab_size=64, d_model=32, layers=8, query_heads=4, kv_heads=1, max_context=64))),
        ("v2_8L", PRAXISV2Model(PRAXISV2Config(vocab_size=64, d_model=32, layers=8, query_heads=4, kv_heads=1, max_context=64))),
    ]:
        m.eval()
        x = torch.randint(0, 64, (1, 12))
        with torch.no_grad():
            full, _ = m.forward_with_state(x, state=None)
            # Equal chunks [4,4,4] silently diverge because stale v_anchor0 is reused!
            st = None
            parts = []
            for p in (0, 4, 8):
                o, st = m.forward_with_state(x[:, p : p + 4], state=st)
                parts.append(o)
            eq_diff = float((full - torch.cat(parts, dim=1)).abs().max())
            # Unequal chunks [4, 8] crash!
            crashed = ""
            try:
                st2 = None
                _, st2 = m.forward_with_state(x[:, :4], state=st2)
                _, st2 = m.forward_with_state(x[:, 4:], state=st2)
            except Exception as exc:
                crashed = f"{type(exc).__name__}: {exc}"
        issue05[name] = {"equal_4x3_max_diff": round(eq_diff, 5), "unequal_4_8_error": crashed}

    # Prove ISSUE-07: V2 ignores backend='flash_attn'
    m_fa = PRAXISV2Model(PRAXISV2Config(vocab_size=64, d_model=32, layers=4, backend="flash_attn"))
    try:
        _ = m_fa(torch.randint(0, 64, (1, 8)))
        v2_flash_ignored = True
    except RuntimeError:
        v2_flash_ignored = False

    return {"oracle_cases_verified": checked, "issue05_repro": issue05, "issue07_v2_ignored_flash_attn": v2_flash_ignored}


def make_control(kind: str, vocab: int = 64, d_model: int = 32, max_ctx: int = 512):
    if d_model == 32:
        if kind == "gqa":
            return GQATransformer(GQAConfig(vocab_size=vocab, d_model=32, layers=4, query_heads=4, kv_heads=1, ffn_hidden=64, max_context=max_ctx, backend="math"))
        if kind == "praxis_v1":
            return PRAXISModel(praxis_tiny_config(vocab_size=vocab, max_context=max_ctx))
        if kind == "praxis_v2":
            return PRAXISV2Model(PRAXISV2Config(vocab_size=vocab, d_model=32, layers=4, query_heads=4, kv_heads=1, ffn_hidden=42, ffn_hidden_shared=45, ctx_rank=16, chunk_size=16, max_context=max_ctx))
    else:
        if kind == "gqa":
            return GQATransformer(GQAConfig(vocab_size=vocab, d_model=64, layers=4, query_heads=4, kv_heads=1, ffn_hidden=128, max_context=max_ctx, backend="math"))
        if kind == "praxis_v1":
            return PRAXISModel(PRAXISConfig(vocab_size=vocab, d_model=64, layers=4, query_heads=4, kv_heads=1, ffn_hidden=98, ffn_hidden_shared=104, ctx_rank=24, chunk_size=16, max_context=max_ctx))
        if kind == "praxis_v2":
            return PRAXISV2Model(PRAXISV2Config(vocab_size=vocab, d_model=64, layers=4, query_heads=4, kv_heads=1, ffn_hidden=96, ffn_hidden_shared=102, ctx_rank=24, chunk_size=16, max_context=max_ctx))
    raise ValueError(kind)


def run_retrieval_repro(kind: str, task: str, seed: int) -> dict:
    torch.set_num_threads(4)
    random.seed(seed); torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    vocab = 80 if task in ("two_hop", "three_hop") else 64
    steps = {"distractor_64": 1200, "long_assoc_64": 800, "two_hop": 1000, "three_hop": 1000}[task]
    batch = 12
    m = make_control(kind, vocab=vocab, d_model=32, max_ctx=256)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)

    def _get_batch(gen: torch.Generator):
        if task == "distractor_64":
            return unique_associative(batch, 4, 64, 16, vocab, gen)
        if task == "long_assoc_64":
            return unique_associative(batch, 4, 4, 64, vocab, gen)
        if task == "two_hop":
            return multihop_graph_batch(batch, hops=2, chains=3, distractors=6, vocab=vocab, g=gen)
        return multihop_graph_batch(batch, hops=3, chains=2, distractors=4, vocab=vocab, g=gen)

    t0 = time.perf_counter()
    m.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        b = _get_batch(g)
        loss = answer_loss(m(b.tokens), b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    elapsed = time.perf_counter() - t0

    m.eval(); eg = torch.Generator().manual_seed(900000 + seed)
    correct, total = 0, 0
    with torch.no_grad():
        for _ in range(16):
            eb = _get_batch(eg)
            pred = m(eb.tokens)[torch.arange(batch), eb.answer_positions].argmax(-1)
            correct += int((pred == eb.answers).sum())
            total += batch
    lo, hi = wilson_interval(correct, total)
    row = {
        "task": task, "model": kind, "seed": seed, "params": parameter_count(m),
        "steps": steps, "seconds": round(elapsed, 2), "eval_n": total,
        "eval_acc": round(correct / total, 4), "wilson_lo": round(lo, 4), "wilson_hi": round(hi, 4),
    }
    del m, opt; gc.collect()
    return row


def run_lm_repro(kind: str, seed: int, data: dict) -> dict:
    torch.set_num_threads(4)
    random.seed(seed); torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    m = make_control(kind, vocab=512, d_model=64, max_ctx=128)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
    train_ids = data["train_ids"]
    steps, batch, seq_len = 400, 8, 64
    t0 = time.perf_counter()
    m.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        starts = torch.randint(0, len(train_ids) - seq_len, (batch,), generator=g)
        bx = torch.stack([train_ids[int(i) : int(i) + seq_len] for i in starts])
        loss = next_token_loss(m(bx), bx); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    elapsed = time.perf_counter() - t0
    v_id = (eval_split(m, data["val_in_domain"]["go"], 64, 1001) + eval_split(m, data["val_in_domain"]["javascript"], 64, 1002) + eval_split(m, data["val_in_domain"]["python"], 64, 1003)) / 3.0
    v_ood = eval_split(m, data["val_ood_rust"], 64, 1004)
    row = {
        "task": "mink_lm_T64", "model": kind, "seed": seed, "params": parameter_count(m),
        "steps": steps, "seconds": round(elapsed, 2), "eval_n": 32 * 64,
        "eval_acc": round(v_id, 4), "val_ood_rust": round(v_ood, 4),
    }
    del m, opt; gc.collect()
    return row


def main() -> None:
    out_dir = PX / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    bug_info = verify_oracles_and_bugs()
    (PX / "experiments/results/bug_and_oracle_repro.json").write_text(json.dumps(bug_info, indent=2), encoding="utf-8")
    print("ORACLE & BUG REPRO:", json.dumps(bug_info), flush=True)

    out_csv = out_dir / "baseline_reproduction.csv"
    fields = ["task", "model", "seed", "params", "steps", "seconds", "eval_n", "eval_acc", "wilson_lo", "wilson_hi", "val_ood_rust"]
    rows = []
    for task in ("distractor_64", "long_assoc_64", "two_hop", "three_hop"):
        for kind in ("gqa", "praxis_v1", "praxis_v2"):
            for seed in (0, 1, 2):
                r = run_retrieval_repro(kind, task, seed)
                rows.append(r); write_csv_incremental(out_csv, r, fields, reset=(len(rows) == 1))
                print(json.dumps(r), flush=True)

    tok = MINKTokenizerAdapter()
    data = build_domain_splits(tok)
    for kind in ("gqa", "praxis_v1", "praxis_v2"):
        for seed in (0, 1, 2):
            r = run_lm_repro(kind, seed, data)
            rows.append(r); write_csv_incremental(out_csv, r, fields, reset=False)
            print(json.dumps(r), flush=True)
    print(f"Saved {len(rows)} rows to {out_csv}", flush=True)


if __name__ == "__main__":
    main()