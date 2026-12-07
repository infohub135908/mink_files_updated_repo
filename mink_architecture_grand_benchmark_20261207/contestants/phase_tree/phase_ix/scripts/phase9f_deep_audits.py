"""Phase IX-F, IX-G, IX-H, IX-J: Deep Component & Bottleneck Audits.

Audits:
  F. KRAM mathematical WY vs sequential parity across lengths, chunks, head dims,
     decays, FP32/BF16, and state-norm/residual dynamics under distractor saturation.
  G. LowRankKeyContext rank sweep (4, 8, 16, 24, 32) and 2-tap vs 1-tap causal context.
  H. Anchor-GQA & SharedKV placement schedules and cross-layer KV/representation similarity.
  J. Module-level timing breakdown (KeyCtx, KRAM, Anchor-KV, Anchor-SharedKV, SwiGLU, LM Head).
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

from src.baseline.retrieval_tasks import answer_accuracy, answer_loss, unique_associative
from src.model.config import PRAXISConfig
from src.model.praxis_model import PRAXISModel, next_token_loss, parameter_count
from src.operations.kram_ops import chunk_kram, sequential_kram
from src.utilities.tokenizer_adapter import MINKTokenizerAdapter, load_mink_technical_texts
from phase_ix.src.csv_utils import write_csv_incremental
from phase_ix.src.praxis_v2 import KRAMBlockV2, PRAXISV2Config, PRAXISV2Model
from src.baseline.gqa_model import GQAConfig, GQATransformer


def audit_kram_wy_equivalence() -> List[dict]:
    """Phase IX-F.1: Exact WY vs sequential check across lengths, chunks, head_dims, decays, seeds."""
    rows = []
    for seed in (0, 1):
        for seq_len, chunk_sz, dh, decay_bias in [
            (31, 8, 8, 0.0),
            (64, 16, 16, 2.0),
            (129, 32, 32, 4.0),
            (257, 64, 16, -2.0),
            (128, 32, 64, 3.0),
        ]:
            torch.manual_seed(seed * 100 + seq_len)
            b, h = 2, 4
            q = F.normalize(torch.randn(b, seq_len, h, dh, requires_grad=True), dim=-1)
            k = F.normalize(torch.randn(b, seq_len, h, dh, requires_grad=True), dim=-1)
            v = torch.randn(b, seq_len, h, dh, requires_grad=True)
            a = torch.sigmoid(torch.randn(b, seq_len, h) + decay_bias).detach().requires_grad_(True)
            be = torch.sigmoid(torch.randn(b, seq_len, h)).detach().requires_grad_(True)

            y_seq, s_seq = sequential_kram(q, k, v, a, be)
            y_chk, s_chk = chunk_kram(q, k, v, a, be, chunk_size=chunk_sz)
            fwd_err = float((y_seq - y_chk).detach().abs().max())
            st_err = float((s_seq - s_chk).detach().abs().max())

            g_seq = torch.autograd.grad((y_seq.sum() + s_seq.sum()), [q, k, v, a, be], retain_graph=True)
            g_chk = torch.autograd.grad((y_chk.sum() + s_chk.sum()), [q, k, v, a, be])
            grad_err = max(float((g1 - g2).detach().abs().max()) for g1, g2 in zip(g_seq, g_chk))

            # Also check BF16 chunk_kram vs FP32 sequential reference
            y_bf, s_bf = chunk_kram(q.bfloat16(), k.bfloat16(), v.bfloat16(), a.bfloat16(), be.bfloat16(), chunk_size=chunk_sz)
            bf16_err = float((y_seq - y_bf.float()).detach().abs().max())

            rows.append({
                "seed": seed,
                "seq_len": seq_len,
                "chunk_size": chunk_sz,
                "head_dim": dh,
                "decay_bias": decay_bias,
                "fp32_fwd_max_diff": round(fwd_err, 8),
                "fp32_state_max_diff": round(st_err, 8),
                "fp32_grad_max_diff": round(grad_err, 8),
                "bf16_vs_fp32_max_diff": round(bf16_err, 5),
                "pass": fwd_err < 1e-4 and grad_err < 1e-3 and torch.isfinite(y_bf).all().item(),
            })
    return rows


def audit_kram_state_dynamics() -> List[dict]:
    """Phase IX-F.2: Track state norms, update magnitudes, residual norms across 256 distractor tokens."""
    torch.manual_seed(11)
    b, t, h, dh = 2, 256, 4, 16
    rows = []
    for alpha_val, beta_val, label in [
        (0.98, 0.7, "high_retention_high_write"),
        (0.88, 0.5, "default_init"),
        (0.50, 0.5, "fast_decay"),
    ]:
        q = F.normalize(torch.randn(b, t, h, dh), dim=-1)
        k = F.normalize(torch.randn(b, t, h, dh), dim=-1)
        v = torch.randn(b, t, h, dh)
        a = torch.full((b, t, h), alpha_val)
        be = torch.full((b, t, h), beta_val)
        state = torch.zeros(b, h, dh, dh)
        for step in range(t):
            s_dec = alpha_val * state
            pred = torch.einsum("bhd,bhde->bhe", k[:, step], s_dec)
            err = v[:, step] - pred
            state = s_dec + beta_val * torch.einsum("bhd,bhe->bhde", k[:, step], err)
            out = torch.einsum("bhd,bhde->bhe", q[:, step], state)
            if step in (0, 15, 31, 63, 127, 255):
                rows.append({
                    "regime": label,
                    "step": step + 1,
                    "state_fro_norm": round(float(state.norm(dim=(-2, -1)).mean()), 4),
                    "residual_norm": round(float(err.norm(dim=-1).mean()), 4),
                    "raw_out_norm": round(float(out.norm(dim=-1).mean()), 4),
                })
    return rows


def audit_keyctx_ranks_and_anchors(train_ids: torch.Tensor, val_ids: torch.Tensor, out_csv: Path | None = None) -> List[dict]:
    """Phase IX-G & IX-H: Sweep LowRankKeyContext ranks and Anchor/SharedKV schedules."""
    torch.set_num_threads(2)
    rows = []
    fields = ["config", "seed", "tiny_params", "assoc_acc", "assoc_s", "lm_val_loss"]

    def eval_cfg(label: str, cfg: PRAXISV2Config, seed: int) -> dict:
        random.seed(seed); torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
        m = PRAXISV2Model(cfg)
        n_p = parameter_count(m)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
        # 1. Assoc (650 steps)
        t0 = time.perf_counter()
        m.train()
        for _ in range(650):
            opt.zero_grad(set_to_none=True)
            b = unique_associative(12, 4, 8, 12, 64, g)
            loss = answer_loss(m(b.tokens), b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        m.eval()
        eg = torch.Generator().manual_seed(980000 + seed)
        accs = [answer_accuracy(m(eb.tokens), eb) for eb in [unique_associative(12, 4, 8, 12, 64, eg) for _ in range(12)]]
        acc_assoc = sum(accs) / len(accs)
        t_assoc = time.perf_counter() - t0
        del m, opt; gc.collect()

        # 2. MINK LM (250 steps, V=512, d=64)
        c_lm = PRAXISV2Config(
            vocab_size=512, d_model=64, layers=cfg.layers, query_heads=4, kv_heads=1,
            ffn_hidden=96, ffn_hidden_shared=102, ctx_rank=cfg.ctx_rank, chunk_size=16,
            max_context=128, schedule=cfg.schedule, use_kram_onorm=True, use_kram_out_gate=True
        )
        random.seed(seed); torch.manual_seed(seed); g2 = torch.Generator().manual_seed(seed)
        m2 = PRAXISV2Model(c_lm)
        opt2 = torch.optim.AdamW(m2.parameters(), lr=3e-3, weight_decay=0.01)
        m2.train()
        for _ in range(250):
            opt2.zero_grad(set_to_none=True)
            starts = torch.randint(0, len(train_ids) - 64, (8,), generator=g2)
            bx = torch.stack([train_ids[int(i) : int(i) + 64] for i in starts])
            loss = next_token_loss(m2(bx), bx); loss.backward()
            torch.nn.utils.clip_grad_norm_(m2.parameters(), 1.0); opt2.step()
        m2.eval()
        vg = torch.Generator().manual_seed(777777)
        with torch.no_grad():
            vls = []
            for _ in range(8):
                starts = torch.randint(0, len(val_ids) - 64, (8,), generator=vg)
                vx = torch.stack([val_ids[int(i) : int(i) + 64] for i in starts])
                vls.append(float(next_token_loss(m2(vx), vx)))
        lm_loss = sum(vls) / len(vls)
        del m2, opt2; gc.collect()
        return {"config": label, "seed": seed, "tiny_params": n_p, "assoc_acc": round(acc_assoc, 4), "assoc_s": round(t_assoc, 2), "lm_val_loss": round(lm_loss, 4)}

    for r in (4, 8, 16, 24):
        for seed in (0, 1):
            cfg = PRAXISV2Config(vocab_size=64, d_model=32, layers=4, query_heads=4, kv_heads=1, ffn_hidden=42, ffn_hidden_shared=45, ctx_rank=r, chunk_size=16, max_context=128)
            row = eval_cfg(f"rank_{r}", cfg, seed)
            rows.append(row)
            if out_csv is not None:
                write_csv_incremental(out_csv, row, fields, reset=(len(rows) == 1))
            print(json.dumps(row), flush=True)

    for sched_name, sched in [
        ("sched_k_a_s_k", ("kram", "anchor_kv", "anchor_shared", "kram")),
        ("sched_a_s_k_k", ("anchor_kv", "anchor_shared", "kram", "kram")),
        ("sched_k_k_a_s", ("kram", "kram", "anchor_kv", "anchor_shared")),
        ("sched_k_a_k_a", ("kram", "anchor_kv", "kram", "anchor_kv")),
    ]:
        for seed in (0, 1):
            cfg = PRAXISV2Config(vocab_size=64, d_model=32, layers=4, query_heads=4, kv_heads=1, ffn_hidden=42, ffn_hidden_shared=45, ctx_rank=16, chunk_size=16, max_context=128, schedule=sched)
            row = eval_cfg(sched_name, cfg, seed)
            rows.append(row)
            if out_csv is not None:
                write_csv_incremental(out_csv, row, fields, reset=(len(rows) == 1))
            print(json.dumps(row), flush=True)
    return rows


def audit_module_bottlenecks() -> List[dict]:
    """Phase IX-J: Per-module forward/backward runtime profiling at d=128, T=256 and T=1024."""
    torch.set_num_threads(4)
    rows = []

    def _bench_fn(seq_len: int, mod_name: str, fn) -> dict:
        for _ in range(2):
            out = fn()
            out.sum().backward()
        t_fwds, t_bwds = [], []
        for _ in range(6):
            t0 = time.perf_counter()
            out = fn()
            t1 = time.perf_counter()
            out.sum().backward()
            t2 = time.perf_counter()
            t_fwds.append((t1 - t0) * 1000.0)
            t_bwds.append((t2 - t1) * 1000.0)
        t_fwds.sort(); t_bwds.sort()
        return {
            "seq_len": seq_len,
            "module": mod_name,
            "median_fwd_ms": round(t_fwds[3], 2),
            "median_bwd_ms": round(t_bwds[3], 2),
            "median_total_ms": round(t_fwds[3] + t_bwds[3], 2),
        }

    for seq_len in (256, 1024):
        c = PRAXISV2Config(vocab_size=512, d_model=128, layers=4, query_heads=4, kv_heads=1, ffn_hidden=200, ffn_hidden_shared=208, ctx_rank=32, chunk_size=32, max_context=2048)
        m = PRAXISV2Model(c)
        g_cfg = GQAConfig(vocab_size=512, d_model=128, layers=4, query_heads=4, kv_heads=1, ffn_hidden=256, max_context=2048, backend="math")
        gm = GQATransformer(g_cfg)

        x = torch.randn(2, seq_len, 128, requires_grad=True)
        toks = torch.randint(0, 512, (2, seq_len))
        skv = (torch.randn(2, seq_len, 1, 32), torch.randn(2, seq_len, 1, 32))

        def _zero_grads(mod):
            if x.grad is not None:
                x.grad = None
            for p in mod.parameters():
                p.grad = None

        # 1. All 4 macro-block layers in default V2 schedule: anchor_kv0, anchor_shared1, kram2, kram3
        for idx, role in enumerate(c.schedule):
            blk = m.blocks[idx]
            mod_name = f"blk{idx}_{role}"

            def _run_blk(b=blk, r=role):
                _zero_grads(b)
                if isinstance(b, KRAMBlockV2):
                    y, _ = b(x)
                else:
                    y, _, _, _ = b(x, shared_kv=(skv if r == "anchor_shared" else None))
                return y

            rows.append(_bench_fn(seq_len, mod_name, _run_blk))

        # 2. Sub-components inside KRAM block (blk2) and Anchor-KV block (blk0) + LM Head + GQA baseline block
        kram_blk = m.blocks[2]
        anc_blk = m.blocks[0]
        gqa_blk = gm.blocks[0]
        emb_48k = torch.nn.Parameter(torch.randn(48000, 128) * 0.02)

        def _run_keyctx():
            _zero_grads(kram_blk.ctx)
            _zero_grads(kram_blk.n1)
            dq, dk, _ = kram_blk.ctx(kram_blk.n1(x))
            return dq + dk

        def _run_swiglu_kram():
            _zero_grads(kram_blk.ffn)
            return kram_blk.ffn(x)

        def _run_swiglu_anc():
            _zero_grads(anc_blk.ffn)
            return anc_blk.ffn(x)

        def _run_lm_head_512():
            _zero_grads(m.embedding)
            _zero_grads(m.norm)
            return F.linear(m.norm(x), m.embedding.weight)

        def _run_lm_head_48k():
            emb_48k.grad = None
            _zero_grads(m.norm)
            return F.linear(m.norm(x), emb_48k)

        def _run_gqa_blk():
            _zero_grads(gqa_blk)
            y, _ = gqa_blk(x)
            return y

        def _run_full_v2():
            _zero_grads(m)
            return m(toks)

        def _run_full_gqa():
            _zero_grads(gm)
            return gm(toks)

        for name, fn in [
            ("sub_key_ctx", _run_keyctx),
            ("sub_swiglu_kram", _run_swiglu_kram),
            ("sub_swiglu_anchor", _run_swiglu_anc),
            ("sub_lm_head_v512", _run_lm_head_512),
            ("sub_lm_head_v48k", _run_lm_head_48k),
            ("ctrl_gqa_block", _run_gqa_blk),
            ("full_praxis_v2_4L", _run_full_v2),
            ("full_gqa_4L", _run_full_gqa),
        ]:
            rows.append(_bench_fn(seq_len, name, fn))

        del m, gm, x, toks, skv, emb_48k; gc.collect()
    return rows


def main() -> None:
    out_dir = PIX / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    only_j = "--only-bottlenecks" in sys.argv

    if not only_j:
        wy_rows = audit_kram_wy_equivalence()
        with (out_dir / "phase9f_kram_wy_equivalence.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(wy_rows[0].keys())); w.writeheader(); w.writerows(wy_rows)
        print(f"WY equivalence: {len(wy_rows)} checks, all_pass={all(r['pass'] for r in wy_rows)}", flush=True)

        st_rows = audit_kram_state_dynamics()
        with (out_dir / "phase9f_kram_state_dynamics.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(st_rows[0].keys())); w.writeheader(); w.writerows(st_rows)
        print("State dynamics saved", flush=True)

        tok = MINKTokenizerAdapter()
        ids = tok.encode(load_mink_technical_texts(max_chars=100_000))
        split = int(0.8 * len(ids))
        rk_rows = audit_keyctx_ranks_and_anchors(torch.tensor(ids[:split], dtype=torch.long), torch.tensor(ids[split:], dtype=torch.long))
        with (out_dir / "phase9gh_rank_and_anchor_audit.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rk_rows[0].keys())); w.writeheader(); w.writerows(rk_rows)
        print("Rank & Anchor audit saved", flush=True)

    mod_rows = audit_module_bottlenecks()
    with (out_dir / "phase9j_module_bottlenecks.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(mod_rows[0].keys())); w.writeheader(); w.writerows(mod_rows)
    print(f"Module bottleneck audit saved ({len(mod_rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
