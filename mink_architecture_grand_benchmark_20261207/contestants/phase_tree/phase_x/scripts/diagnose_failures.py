"""Phase X-C / X-D / X-E Deep Internal Telemetry & Root-Cause Diagnostics.

Instruments every layer of frozen PRAXIS-V2 and controls during training/eval on:
  1. distractor_64: per-layer input/output RMS, delta_ratio, attention entropy,
     target attention mass, key cosine similarity, top1-top2 margin, out_gate stats.
  2. long_assoc_64 & 128: KRAM out_gate activations at query vs non-query tokens,
     gate saturation, KRAM state norms, and with/without out_gate trajectories.
  3. cold two_hop & three_hop: answer-only vs intermediate-hop supervision + 2000-step
     credit-assignment probe for GQA-4L vs PRAXIS-V1 vs PRAXIS-V2.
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
PX = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline.gqa_model import GQAConfig, GQATransformer
from src.baseline.retrieval_tasks import answer_accuracy, answer_loss, unique_associative
from src.operations.kram_ops import apply_rope
from phase_ix.src.csv_utils import write_csv_incremental
from phase_ix.src.praxis_v2 import AnchorGQABlockV2, KRAMBlockV2, PRAXISV2Config, PRAXISV2Model
from phase_x.src.phase_x_benchmarks import multihop_graph_batch


@torch.no_grad()
def profile_v2_internals(model: PRAXISV2Model, tokens: torch.Tensor, answer_pos: torch.Tensor, answers: torch.Tensor, n_records: int) -> dict:
    model.eval()
    h = model.embedding(tokens)
    b, t, _ = h.shape
    shared_kv = None
    v_anchor0 = None
    pos = torch.arange(t, device=h.device)
    diag: Dict[str, float] = {}

    for idx, blk in enumerate(model.blocks):
        in_rms = float(h.square().mean().sqrt())
        diag[f"blk{idx}_in_rms"] = round(in_rms, 4)
        if isinstance(blk, AnchorGQABlockV2):
            u = blk.n1(h)
            dq, dk, _ = blk.ctx(u) if blk.ctx is not None else (None, None, None)
            q_in = blk.q(u) + (dq if dq is not None else 0)
            q = apply_rope(q_in.view(b, t, blk.query_heads, blk.head_dim), pos)
            if blk.q_norm is not None:
                q = blk.q_norm(q)
            if blk.produce_kv:
                k_in = blk.k(u) + (dk if dk is not None else 0)
                k_new = apply_rope(k_in.view(b, t, blk.kv_heads, blk.head_dim), pos)
                if blk.k_norm is not None:
                    k_new = blk.k_norm(k_new)
                v_new = blk.v(u).view(b, t, blk.kv_heads, blk.head_dim)
                shared_kv_tmp = (k_new, v_new)
            else:
                shared_kv_tmp = shared_kv

            kf, vf = shared_kv_tmp
            rep = blk.query_heads // blk.kv_heads
            kr = kf.repeat_interleave(rep, dim=2)
            scores = torch.einsum("bthd,bshd->bhts", q, kr) * (blk.head_dim ** -0.5)
            if blk.logit_scale is not None:
                scores = scores * blk.logit_scale.exp().view(1, blk.query_heads, 1, 1)
            mask = torch.ones(t, t, device=h.device, dtype=torch.bool).tril()
            probs = scores.masked_fill(~mask[None, None], float("-inf")).softmax(-1)  # [B, H, T, T]

            # Attention entropy & target attention mass at query position
            ents, t_masses = [], []
            for bi in range(b):
                qp = int(answer_pos[bi])
                p_row = probs[bi, :, qp, : qp + 1].clamp(min=1e-12)
                ents.append(float(-(p_row * p_row.log()).sum(-1).mean()))
                qkey = int(tokens[bi, qp])
                val_pos = None
                for r in range(n_records):
                    if int(tokens[bi, 3 * r]) == qkey:
                        val_pos = 3 * r + 1
                if val_pos is not None:
                    t_masses.append(float(probs[bi, :, qp, val_pos].max()))

            # Record key cosine similarity at value positions
            if blk.produce_kv and n_records >= 2:
                val_pos_list = [3 * r + 1 for r in range(n_records)]
                k_recs = F.normalize(kf[0, val_pos_list, 0, :], dim=-1)
                sim = k_recs @ k_recs.T
                off = sim[~torch.eye(n_records, dtype=torch.bool)]
                diag[f"blk{idx}_key_abs_cos"] = round(float(off.abs().mean()), 4)

            diag[f"blk{idx}_attn_entropy"] = round(sum(ents) / max(len(ents), 1), 4)
            diag[f"blk{idx}_target_attn"] = round(sum(t_masses) / max(len(t_masses), 1), 4)
            if blk.logit_scale is not None:
                diag[f"blk{idx}_logit_scale_exp"] = round(float(blk.logit_scale.exp().mean()), 4)

            h_next, shared_kv, v_anchor0, _ = blk(h, shared_kv=shared_kv, v_anchor0=v_anchor0)
        else:
            u = blk.n1(h)
            h_next, st = blk(h)
            sn = float(st.matrix_state.norm(dim=(-2, -1)).mean())
            diag[f"blk{idx}_state_norm"] = round(sn, 4)
            if blk.out_gate is not None:
                og = torch.sigmoid(blk.out_gate(u))
                q_og = og[torch.arange(b), answer_pos].mean()
                sat = float(((og < 0.05) | (og > 0.95)).float().mean())
                diag[f"blk{idx}_gate_mean"] = round(float(og.mean()), 4)
                diag[f"blk{idx}_gate_query"] = round(float(q_og), 4)
                diag[f"blk{idx}_gate_sat_pct"] = round(sat * 100.0, 2)
            diag[f"blk{idx}_res_scale"] = round(float(blk.res_scale.abs().mean()), 4)

        delta = h_next - h
        out_rms = float(h_next.square().mean().sqrt())
        dr = float((delta.norm(dim=-1) / (h.norm(dim=-1) + 1e-8)).mean())
        diag[f"blk{idx}_out_rms"] = round(out_rms, 4)
        diag[f"blk{idx}_delta_ratio"] = round(dr, 4)
        h = h_next

    # Final logit margin
    logits = F.linear(model.norm(h), model.embedding.weight)
    sel = logits[torch.arange(b), answer_pos]
    margins = []
    for bi in range(b):
        ans = int(answers[bi])
        m_other = torch.ones_like(sel[bi], dtype=torch.bool)
        m_other[ans] = False
        margins.append(float(sel[bi, ans] - sel[bi, m_other].max()))
    diag["top1_margin"] = round(sum(margins) / len(margins), 4)
    return diag


def run_distractor_and_gate_diagnostics(out_dir: Path) -> None:
    torch.set_num_threads(4)
    rows = []
    out_csv = out_dir / "diag_distractor_and_gate.csv"

    configs = [
        ("v2_distractor64", dict(records=4, dist=64, qd=16, batch=12, steps=1400, out_gate=True, vocab=64)),
        ("v2_long_assoc128_gated", dict(records=4, dist=4, qd=128, batch=8, steps=900, out_gate=True, vocab=64)),
        ("v2_long_assoc128_ungated", dict(records=4, dist=4, qd=128, batch=8, steps=900, out_gate=False, vocab=64)),
    ]

    all_keys = None
    for label, spec in configs:
        for seed in (0, 1, 2):
            random.seed(seed); torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
            cfg = PRAXISV2Config(
                vocab_size=spec["vocab"], d_model=32, layers=4, query_heads=4, kv_heads=1,
                ffn_hidden=42, ffn_hidden_shared=45, ctx_rank=16, chunk_size=16,
                max_context=256, use_kram_out_gate=spec["out_gate"],
            )
            m = PRAXISV2Model(cfg)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
            eg_fixed = torch.Generator().manual_seed(920000 + seed)
            eval_probe = unique_associative(spec["batch"], spec["records"], spec["dist"], spec["qd"], spec["vocab"], eg_fixed)

            t0 = time.perf_counter()
            for step in range(1, spec["steps"] + 1):
                m.train()
                opt.zero_grad(set_to_none=True)
                b = unique_associative(spec["batch"], spec["records"], spec["dist"], spec["qd"], spec["vocab"], g)
                loss = answer_loss(m(b.tokens), b)
                loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
                opt.step()

                if step in (300, 700, spec["steps"]):
                    m.eval()
                    eg = torch.Generator().manual_seed(921000 + seed)
                    with torch.no_grad():
                        accs = [answer_accuracy(m(eb.tokens), eb) for eb in [unique_associative(spec["batch"], spec["records"], spec["dist"], spec["qd"], spec["vocab"], eg) for _ in range(16)]]
                        tel = profile_v2_internals(m, eval_probe.tokens, eval_probe.answer_positions, eval_probe.answers, spec["records"])
                    row = {
                        "config": label, "seed": seed, "step": step,
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                        "grad_norm": round(gn, 4),
                        "train_loss": round(float(loss.detach()), 4),
                        "eval_acc": round(sum(accs) / len(accs), 4),
                        **tel,
                    }
                    if all_keys is None:
                        all_keys = list(row.keys())
                    else:
                        for k in row.keys():
                            if k not in all_keys:
                                all_keys.append(k)
                    rows.append(row)
                    write_csv_incremental(out_csv, row, all_keys, reset=(len(rows) == 1))
                    print(json.dumps({"config": label, "seed": seed, "step": step, "acc": row["eval_acc"], "blk0_dr": row["blk0_delta_ratio"], "blk2_gate_q": row.get("blk2_gate_query", None), "blk0_attn": row.get("blk0_target_attn", None)}), flush=True)
            del m, opt; gc.collect()


def run_multihop_diagnostic(out_dir: Path) -> None:
    """Isolate why 4L GQA & PRAXIS-V2 fail cold 2-hop: steps/supervision vs SharedKV depth."""
    torch.set_num_threads(4)
    out_csv = out_dir / "diag_multihop_rootcause.csv"
    fields = ["variant", "supervision", "layers", "seed", "steps", "seconds", "hop1_probe_acc", "final_acc"]
    rows = []

    for label, kind, layers, sched, sup_mode, steps in [
        ("gqa_4L_ans_only", "gqa", 4, None, "answer_only", 1800),
        ("v2_4L_ans_only", "praxis_v2", 4, ("anchor_kv", "anchor_shared", "kram", "kram"), "answer_only", 1800),
        ("v2_4L_all_anchor_ans_only", "praxis_v2", 4, ("anchor_kv", "anchor_kv", "anchor_kv", "anchor_kv"), "answer_only", 1800),
        ("gqa_4L_aux_hop1", "gqa", 4, None, "aux_hop1", 1800),
        ("v2_4L_aux_hop1", "praxis_v2", 4, ("anchor_kv", "anchor_shared", "kram", "kram"), "aux_hop1", 1800),
        ("v2_4L_all_anchor_aux_hop1", "praxis_v2", 4, ("anchor_kv", "anchor_kv", "anchor_kv", "anchor_kv"), "aux_hop1", 1800),
    ]:
        for seed in (0, 1):
            random.seed(seed); torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
            vocab = 80
            if kind == "gqa":
                m = GQATransformer(GQAConfig(vocab_size=vocab, d_model=32, layers=layers, query_heads=4, kv_heads=1, ffn_hidden=64, max_context=128))
            else:
                m = PRAXISV2Model(PRAXISV2Config(vocab_size=vocab, d_model=32, layers=layers, query_heads=4, kv_heads=1, ffn_hidden=42, ffn_hidden_shared=45, ctx_rank=16, chunk_size=16, max_context=128, schedule=sched))
            # Auxiliary probe head for hop-1 node if sup_mode == aux_hop1 (measures whether intermediate hop-1 is even computed!)
            hop_head = torch.nn.Linear(32, vocab, bias=False) if sup_mode == "aux_hop1" else None
            params = list(m.parameters()) + (list(hop_head.parameters()) if hop_head is not None else [])
            opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=0.01)

            t0 = time.perf_counter()
            for step in range(1, steps + 1):
                m.train()
                opt.zero_grad(set_to_none=True)
                b = multihop_graph_batch(12, hops=2, chains=3, distractors=6, vocab=vocab, g=g, edge_parity=0)
                if sup_mode == "answer_only":
                    logits = m(b.tokens)
                    loss = F.cross_entropy(logits[torch.arange(12), b.answer_positions], b.answers)
                else:
                    # Run through block 1 to inspect intermediate hop-1 representation at answer_pos
                    h = m.embedding(b.tokens)
                    skv = None; va0 = None
                    for idx, blk in enumerate(m.blocks):
                        if isinstance(blk, KRAMBlockV2):
                            h, _ = blk(h)
                        elif isinstance(blk, AnchorGQABlockV2):
                            h, skv, va0, _ = blk(h, shared_kv=skv, v_anchor0=va0)
                        else:
                            h = blk(h)
                        if idx == 1:
                            h_mid = h[torch.arange(12), b.answer_positions]
                    logits = F.linear(m.norm(h), m.embedding.weight)
                    loss_ans = F.cross_entropy(logits[torch.arange(12), b.answer_positions], b.answers)
                    loss_hop1 = F.cross_entropy(hop_head(h_mid), b.hop_targets[:, 0])
                    loss = loss_ans + 0.5 * loss_hop1
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()

            elapsed = time.perf_counter() - t0
            m.eval(); eg = torch.Generator().manual_seed(930000 + seed)
            accs, h1s = [], []
            with torch.no_grad():
                for _ in range(16):
                    # Test on UNSEEN edge_parity=1 compositional combinations!
                    eb = multihop_graph_batch(12, hops=2, chains=3, distractors=6, vocab=vocab, g=eg, edge_parity=1)
                    if sup_mode == "answer_only":
                        logits = m(eb.tokens)
                        accs.append(float((logits[torch.arange(12), eb.answer_positions].argmax(-1) == eb.answers).float().mean()))
                    else:
                        h = m.embedding(eb.tokens)
                        skv = None; va0 = None
                        for idx, blk in enumerate(m.blocks):
                            if isinstance(blk, KRAMBlockV2):
                                h, _ = blk(h)
                            elif isinstance(blk, AnchorGQABlockV2):
                                h, skv, va0, _ = blk(h, shared_kv=skv, v_anchor0=va0)
                            else:
                                h = blk(h)
                            if idx == 1:
                                h_mid = h[torch.arange(12), eb.answer_positions]
                        logits = F.linear(m.norm(h), m.embedding.weight)
                        accs.append(float((logits[torch.arange(12), eb.answer_positions].argmax(-1) == eb.answers).float().mean()))
                        h1s.append(float((hop_head(h_mid).argmax(-1) == eb.hop_targets[:, 0]).float().mean()))

            r = {
                "variant": label, "supervision": sup_mode, "layers": layers, "seed": seed,
                "steps": steps, "seconds": round(elapsed, 2),
                "hop1_probe_acc": round(sum(h1s) / len(h1s), 4) if h1s else None,
                "final_acc": round(sum(accs) / len(accs), 4),
            }
            rows.append(r)
            write_csv_incremental(out_csv, r, fields, reset=(len(rows) == 1))
            print(json.dumps(r), flush=True)
            del m, opt; gc.collect()


def main() -> None:
    out_dir = PX / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    run_distractor_and_gate_diagnostics(out_dir)
    run_multihop_diagnostic(out_dir)


if __name__ == "__main__":
    main()
