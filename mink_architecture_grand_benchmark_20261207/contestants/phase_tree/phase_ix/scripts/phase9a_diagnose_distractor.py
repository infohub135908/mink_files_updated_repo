"""Phase IX-A Step 1: Reproduce distractor_heavy failure, inspect internal representations,
and trace a controlled distractor/record/distance difficulty ladder for PRAXIS vs GQA.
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
PIX = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline.gqa_model import GQAConfig, GQATransformer
from src.baseline.retrieval_tasks import QUERY, SEP, answer_accuracy, answer_loss, unique_associative
from src.model.config import praxis_tiny_config
from src.model.praxis_model import PRAXISModel, parameter_count


def make_model(kind: str, vocab: int = 64, max_ctx: int = 512):
    if kind == "gqa":
        return GQATransformer(
            GQAConfig(vocab_size=vocab, d_model=32, layers=4, query_heads=4, kv_heads=1, ffn_hidden=64, max_context=max_ctx, backend="math")
        )
    return PRAXISModel(praxis_tiny_config(vocab_size=vocab, max_context=max_ctx))


@torch.no_grad()
def inspect_praxis_diagnostics(model: PRAXISModel, b_data) -> Dict[str, float]:
    """Measure key similarity, Anchor attention mass on target value, retrieval margin, and KRAM/residual ratio."""
    model.eval()
    tokens = b_data.tokens
    records = b_data.metadata["records"]
    q_pos = b_data.answer_positions  # [B] -> pos of query_key
    x = model.embedding(tokens)

    # Track KRAM_0 output-to-input ratio & state norm
    kram0 = model.blocks[0]
    x_after_kram0, st0 = kram0(x)
    kram_delta = x_after_kram0 - x
    kram_ratio = float((kram_delta.norm(dim=-1) / (x.norm(dim=-1) + 1e-8)).mean())
    kram_state_norm = float(st0.matrix_state.norm(dim=(-2, -1)).mean())

    # Inspect Anchor_KV (block 1) attention distribution & retrieval margin at query position
    anchor1 = model.blocks[1]
    u = anchor1.n1(x_after_kram0)
    dq, dk, _ = anchor1.ctx(u)
    b, t, _ = u.shape
    pos = torch.arange(t, device=u.device)
    from src.operations.kram_ops import apply_rope
    q = anchor1.q_norm(apply_rope((anchor1.q(u) + dq).view(b, t, anchor1.query_heads, anchor1.head_dim), pos))
    k = anchor1.k_norm(apply_rope((anchor1.k(u) + dk).view(b, t, anchor1.kv_heads, anchor1.head_dim), pos))
    kr = k.repeat_interleave(anchor1.query_heads // anchor1.kv_heads, dim=2)
    scores = torch.einsum("bthd,bshd->bhts", q, kr) * (anchor1.head_dim ** -0.5)
    scores = scores * anchor1.logit_scale.exp().view(1, anchor1.query_heads, 1, 1)
    mask = torch.ones(t, t, device=u.device, dtype=torch.bool).tril()
    scores = scores.masked_fill(~mask[None, None], float("-inf"))
    probs = scores.softmax(-1)  # [B, H, T, T]

    # Locate matching value position for each batch item
    target_attn_masses = []
    margins = []
    key_cos_sims = []
    for i in range(b):
        qp = int(q_pos[i])
        qkey = int(tokens[i, qp])
        # Find last matching record's value position (3*r + 1)
        val_pos = None
        record_val_positions = []
        for r in range(records):
            rk = int(tokens[i, 3 * r])
            record_val_positions.append(3 * r + 1)
            if rk == qkey:
                val_pos = 3 * r + 1
        assert val_pos is not None
        # Max across heads for anchor1 attention mass onto target val_pos
        attn_at_qp = probs[i, :, qp, : qp + 1]  # [H, qp+1]
        best_head = int(attn_at_qp[:, val_pos].argmax())
        target_attn_masses.append(float(attn_at_qp[best_head, val_pos]))

        # Retrieval margin on logits
        logits_qp = model(tokens)[i, qp]
        ans = int(b_data.answers[i])
        ans_logit = float(logits_qp[ans])
        mask_other = torch.ones_like(logits_qp, dtype=torch.bool)
        mask_other[ans] = False
        max_other = float(logits_qp[mask_other].max())
        margins.append(ans_logit - max_other)

        # Pairwise cosine similarity between stored key representations at val_positions in anchor1
        k_recs = k[i, record_val_positions, 0, :]  # [records, dh]
        k_normed = F.normalize(k_recs, dim=-1)
        sim_mat = k_normed @ k_normed.T
        off_diag = sim_mat[~torch.eye(records, dtype=torch.bool)]
        key_cos_sims.append(float(off_diag.abs().mean()) if off_diag.numel() else 0.0)

    return {
        "kram0_delta_ratio": round(kram_ratio, 4),
        "kram0_state_norm": round(kram_state_norm, 4),
        "anchor1_maxhead_target_attn": round(sum(target_attn_masses) / len(target_attn_masses), 4),
        "logit_margin": round(sum(margins) / len(margins), 4),
        "key_abs_cos_sim": round(sum(key_cos_sims) / len(key_cos_sims), 4),
    }


def run_condition(
    kind: str,
    records: int,
    distractors: int,
    distance: int,
    steps: int,
    seed: int,
    batch: int = 12,
    lr: float = 3e-3,
    vocab: int = 64,
    diag_probe: bool = False,
) -> dict:
    torch.set_num_threads(4)
    random.seed(seed)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = make_model(kind, vocab=vocab, max_ctx=max(256, records * 3 + distractors + distance + 16))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    checkpoints = {}
    t0 = time.perf_counter()
    model.train()
    last_loss = 0.0
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        b = unique_associative(batch, records, distractors, distance, vocab, g)
        loss = answer_loss(model(b.tokens), b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.detach())
        if step in (700, 1400, 2100):
            model.eval()
            eg = torch.Generator().manual_seed(930000 + seed)
            with torch.no_grad():
                accs = [answer_accuracy(model(eb.tokens), eb) for eb in [unique_associative(batch, records, distractors, distance, vocab, eg) for _ in range(16)]]
            checkpoints[f"acc_{step}"] = round(sum(accs) / len(accs), 4)
            model.train()
    elapsed = time.perf_counter() - t0

    model.eval()
    eg = torch.Generator().manual_seed(940000 + seed)
    eval_batches = [unique_associative(batch, records, distractors, distance, vocab, eg) for _ in range(16)]
    with torch.no_grad():
        accs = [answer_accuracy(model(eb.tokens), eb) for eb in eval_batches]
        diag = inspect_praxis_diagnostics(model, eval_batches[0]) if (diag_probe and kind == "praxis") else {}

    row = {
        "model": kind,
        "seed": seed,
        "params": parameter_count(model),
        "records": records,
        "distractors": distractors,
        "distance": distance,
        "seq_len": records * 3 + distractors + distance + 3,
        "steps": steps,
        "seconds": round(elapsed, 2),
        "final_loss": round(last_loss, 4),
        "eval_acc": round(sum(accs) / len(accs), 4),
        **checkpoints,
        **diag,
    }
    del model, opt
    gc.collect()
    return row


def main() -> None:
    out_dir = PIX / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[dict] = []

    # 1. Exact reproduction + long-horizon probe (2,100 steps) on Phase VIII failing distractor_heavy
    print("=== 1. Reproduce & Long-Horizon Probe (records=6, distractors=20, distance=20) ===", flush=True)
    for kind in ("gqa", "praxis"):
        for seed in (0, 1):
            r = run_condition(kind, records=6, distractors=20, distance=20, steps=2100, seed=seed, diag_probe=True)
            rows.append(r)
            print(json.dumps(r), flush=True)

    # 2. Controlled Distractor Ladder (fix records=4, distance=8; vary distractors = 0, 4, 8, 16, 20, 32, 64)
    print("=== 2. Distractor Ladder (records=4, distance=8, steps=1000) ===", flush=True)
    for dist_cnt in (0, 4, 8, 16, 20, 32, 64):
        for kind in ("gqa", "praxis"):
            for seed in (0, 1):
                r = run_condition(kind, records=4, distractors=dist_cnt, distance=8, steps=1000, seed=seed, diag_probe=True)
                rows.append(r)
                print(json.dumps(r), flush=True)

    # 3. Record-Count Ladder (fix distractors=16, distance=8; vary records = 1, 2, 4, 6, 8)
    print("=== 3. Record-Count Ladder (distractors=16, distance=8, steps=1000) ===", flush=True)
    for rec in (1, 2, 4, 6, 8):
        for kind in ("gqa", "praxis"):
            r = run_condition(kind, records=rec, distractors=16, distance=8, steps=1000, seed=0, diag_probe=True)
            rows.append(r)
            print(json.dumps(r), flush=True)

    all_keys: List[str] = []
    for row in rows:
        for k in row.keys():
            if k not in all_keys:
                all_keys.append(k)
    out_csv = out_dir / "phase9a_distractor_diagnosis.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_keys)
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} rows to {out_csv}", flush=True)


if __name__ == "__main__":
    main()
