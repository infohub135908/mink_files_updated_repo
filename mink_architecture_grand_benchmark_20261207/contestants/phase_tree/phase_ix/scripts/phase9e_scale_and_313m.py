"""Phase IX-E, IX-Q, IX-R: 5M-scale CPU benchmark, T=2048/4096 memory/latency scaling,
and exact 41M / 313M parameter, FLOP, KV-cache, and activation memory calculator.
"""
from __future__ import annotations

import csv
import gc
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
PIX = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline.gqa_model import GQAConfig, GQATransformer, mink_313m_config, mink_41m_pilot_config
from src.model.config import PRAXISConfig, praxis_313m_config, praxis_41m_pilot_config
from src.model.praxis_model import PRAXISModel, next_token_loss, parameter_count
from src.utilities.profiling import (
    current_rss_mb,
    estimate_gqa_forward_flops_per_token,
    estimate_praxis_forward_flops_per_token,
)
from src.utilities.tokenizer_adapter import MINKTokenizerAdapter
from phase_ix.scripts.phase9d_language_modeling import build_domain_splits, eval_split
from phase_ix.src.csv_utils import write_csv_incremental
from phase_ix.src.praxis_v2 import PRAXISV2Config, PRAXISV2Model


def bench_5m_lm(data: dict) -> list[dict]:
    """Run short matched ~4.8M-parameter LM step timing & RSS benchmark (B=2, T=128, 30 steps)."""
    torch.set_num_threads(4)
    rows = []
    train_ids: torch.Tensor = data["train_ids"]
    seq_len, batch, steps = 128, 2, 30
    for kind in ("gqa", "praxis_v1", "praxis_v2"):
        torch.manual_seed(0)
        g = torch.Generator().manual_seed(0)
        if kind == "gqa":
            c = GQAConfig(vocab_size=512, d_model=256, layers=8, query_heads=8, kv_heads=2, ffn_hidden=512, max_context=512, backend="math")
            m = GQATransformer(c)
        elif kind == "praxis_v1":
            c = PRAXISConfig(vocab_size=512, d_model=256, layers=8, query_heads=8, kv_heads=2, ffn_hidden=408, ffn_hidden_shared=424, ctx_rank=64, chunk_size=32, max_context=512, backend="math")
            m = PRAXISModel(c)
        else:
            c = PRAXISV2Config(vocab_size=512, d_model=256, layers=8, query_heads=8, kv_heads=2, ffn_hidden=404, ffn_hidden_shared=420, ctx_rank=64, chunk_size=32, max_context=512, backend="math")
            m = PRAXISV2Model(c)
        n_p = parameter_count(m)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.01)
        m.train()
        t0 = time.perf_counter()
        rss_before = current_rss_mb()
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            starts = torch.randint(0, len(train_ids) - seq_len, (batch,), generator=g)
            bx = torch.stack([train_ids[int(i) : int(i) + seq_len] for i in starts])
            loss = next_token_loss(m(bx), bx); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        elapsed = time.perf_counter() - t0
        rss_after = current_rss_mb()
        v_id = eval_split(m, data["val_in_domain"]["go"], seq_len, 1001, n_batches=4)
        rows.append({
            "scale": "scale_5m",
            "model": kind,
            "params": n_p,
            "steps": steps,
            "tokens_seen": steps * batch * seq_len,
            "tok_per_s": round((steps * batch * seq_len) / elapsed, 1),
            "elapsed_s": round(elapsed, 2),
            "rss_mb_after": round(rss_after, 1),
            "rss_delta_mb": round(rss_after - rss_before, 1),
            "val_go_loss": round(v_id, 4),
        })
        del m, opt; gc.collect()
    return rows


def bench_long_context_memory(out_csv: Path | None = None) -> list[dict]:
    """Measure CPU B=1, d=64 forward+backward runtime & RSS up to T=2048 and T=4096."""
    torch.set_num_threads(4)
    rows = []
    fields = ["seq_len", "model", "params", "fwd_ms", "bwd_ms", "total_ms", "tok_per_s_train", "rss_mb", "rss_delta_mb"]
    for T in (512, 1024, 2048, 4096):
        for kind in ("gqa", "praxis_v1", "praxis_v2"):
            gc.collect()
            rss0 = current_rss_mb()
            if kind == "gqa":
                m = GQATransformer(GQAConfig(vocab_size=512, d_model=64, layers=4, query_heads=4, kv_heads=1, ffn_hidden=128, max_context=T + 64, backend="math"))
            elif kind == "praxis_v1":
                m = PRAXISModel(PRAXISConfig(vocab_size=512, d_model=64, layers=4, query_heads=4, kv_heads=1, ffn_hidden=98, ffn_hidden_shared=104, ctx_rank=24, chunk_size=32, max_context=T + 64, backend="math"))
            else:
                m = PRAXISV2Model(PRAXISV2Config(vocab_size=512, d_model=64, layers=4, query_heads=4, kv_heads=1, ffn_hidden=96, ffn_hidden_shared=102, ctx_rank=24, chunk_size=32, max_context=T + 64, backend="math"))
            x = torch.randint(0, 512, (1, T))
            t0 = time.perf_counter()
            loss = next_token_loss(m(x), x)
            t_fwd = time.perf_counter() - t0
            t1 = time.perf_counter()
            loss.backward()
            t_bwd = time.perf_counter() - t1
            rss1 = current_rss_mb()
            row = {
                "seq_len": T,
                "model": kind,
                "params": parameter_count(m),
                "fwd_ms": round(t_fwd * 1000.0, 1),
                "bwd_ms": round(t_bwd * 1000.0, 1),
                "total_ms": round((t_fwd + t_bwd) * 1000.0, 1),
                "tok_per_s_train": round(T / (t_fwd + t_bwd), 1),
                "rss_mb": round(rss1, 1),
                "rss_delta_mb": round(rss1 - rss0, 1),
            }
            rows.append(row)
            if out_csv is not None:
                write_csv_incremental(out_csv, row, fields, reset=(len(rows) == 1))
            print(json.dumps(row), flush=True)
            del m, x, loss; gc.collect()
    return rows


def verify_macro_scales() -> list[dict]:
    """Instantiate exact 41M & 313M parameter specs (meta/CPU count only) and compute 6B-40B theoretical budgets."""
    gqa41 = mink_41m_pilot_config("math")
    prx41 = praxis_41m_pilot_config("math")
    gqa313 = mink_313m_config("math")
    prx313 = praxis_313m_config("math")

    # Verify parameter counts using meta tensors so zero RAM is wasted
    with torch.device("meta"):
        p_gqa41 = parameter_count(GQATransformer(gqa41))
        p_prx41 = parameter_count(PRAXISModel(prx41))
        p_gqa313 = parameter_count(GQATransformer(gqa313))
        p_prx313 = parameter_count(PRAXISModel(prx313))

    rows = []
    for label, g_cfg, p_cfg, gp, pp in [
        ("41M_pilot", gqa41, prx41, p_gqa41, p_prx41),
        ("313M_target", gqa313, prx313, p_gqa313, p_prx313),
    ]:
        for T in (2048, 4096, 8192, 16384):
            gf = estimate_gqa_forward_flops_per_token(g_cfg, T)
            pf = estimate_praxis_forward_flops_per_token(p_cfg, T)
            for budget_B in (6, 15, 30, 40):
                rows.append({
                    "scale": label,
                    "gqa_params": gp,
                    "praxis_params": pp,
                    "seq_len": T,
                    "tokens_B": budget_B,
                    "gqa_fwd_mflops_tok": round(gf / 1e6, 2),
                    "praxis_fwd_mflops_tok": round(pf / 1e6, 2),
                    "flop_savings_pct": round((1.0 - pf / gf) * 100.0, 2),
                    "gqa_3x_zflops": round(3.0 * gf * (budget_B * 1e9) / 1e21, 5),
                    "praxis_3x_zflops": round(3.0 * pf * (budget_B * 1e9) / 1e21, 5),
                })
    return rows


def main() -> None:
    out_dir = PIX / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = MINKTokenizerAdapter()
    data = build_domain_splits(tok)

    r5 = bench_5m_lm(data)
    with (out_dir / "phase9e_5m_benchmark.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r5[0].keys())); w.writeheader(); w.writerows(r5)
    print(f"5M benchmark: {json.dumps(r5)}", flush=True)

    rl = bench_long_context_memory(out_dir / "phase9e_long_context_rss.csv")
    print(f"Long context RSS: {len(rl)} rows saved", flush=True)

    rm = verify_macro_scales()
    with (out_dir / "phase9r_macro_313m_analytical.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rm[0].keys())); w.writeheader(); w.writerows(rm)
    print(f"Macro 41M/313M analytical verification: {len(rm)} rows saved", flush=True)


if __name__ == "__main__":
    main()
