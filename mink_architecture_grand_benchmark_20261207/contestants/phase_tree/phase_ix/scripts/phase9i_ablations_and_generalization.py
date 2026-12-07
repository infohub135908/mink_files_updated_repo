"""Phase IX-I & IX-M: Higher-Difficulty Ablation Campaign & OOD Generalization Suite."""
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

from src.baseline.retrieval_tasks import answer_accuracy, answer_loss, unique_associative
from src.model.praxis_model import next_token_loss, parameter_count
from src.utilities.tokenizer_adapter import MINKTokenizerAdapter, load_mink_technical_texts
from phase_ix.scripts.phase9c_associative_reasoning import gen_multihop
from phase_ix.src.csv_utils import write_csv_incremental
from phase_ix.src.praxis_v2 import PRAXISV2Config, PRAXISV2Model


def make_ablation_v2(name: str, vocab: int = 64) -> PRAXISV2Model:
    base = dict(vocab_size=vocab, d_model=32 if vocab == 64 else 64, layers=4, query_heads=4, kv_heads=1, ffn_hidden=42 if vocab == 64 else 96, ffn_hidden_shared=45 if vocab == 64 else 102, ctx_rank=16 if vocab == 64 else 24, chunk_size=16, max_context=256)
    if name == "v2_complete":
        pass
    elif name == "no_kram_onorm":
        base["use_kram_onorm"] = False
    elif name == "no_kram_out_gate":
        base["use_kram_out_gate"] = False
    elif name == "no_key_ctx":
        base["use_key_ctx"] = False
    elif name == "no_qk_norm":
        base["use_qk_norm"] = False
    elif name == "no_kram_all_shared":
        base["schedule"] = ("anchor_kv", "anchor_shared", "anchor_kv", "anchor_shared")
    elif name == "no_shared_kv_1_anchor":
        base["schedule"] = ("kram", "anchor_kv", "kram", "kram")
    elif name == "chunk_4":
        base["chunk_size"] = 4
    elif name == "chunk_32":
        base["chunk_size"] = 32
    elif name == "anchor_diff_gate":
        base["use_anchor_diff_gate"] = True
    elif name == "kram0_v1_schedule":
        base["schedule"] = ("kram", "anchor_kv", "anchor_shared", "kram")
    else:
        raise ValueError(name)
    return PRAXISV2Model(PRAXISV2Config(**base))


def run_ablation(name: str, task: str, seed: int, train_ids=None, val_ids=None) -> dict:
    torch.set_num_threads(2); random.seed(seed); torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    vocab = 512 if task == "mink_lm" else 64
    m = make_ablation_v2(name, vocab=vocab)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
    steps = {"distractor_16": 1000, "collision_base": 800, "long_assoc_64": 800, "mink_lm": 260}[task]
    t0 = time.perf_counter()
    m.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        if task == "distractor_16":
            b = unique_associative(12, 4, 16, 12, vocab, g); loss = answer_loss(m(b.tokens), b)
        elif task == "long_assoc_64":
            b = unique_associative(12, 4, 4, 64, vocab, g); loss = answer_loss(m(b.tokens), b)
        elif task == "collision_base":
            b = unique_associative(12, 4, 4, 8, vocab, g, collision=True); loss = answer_loss(m(b.tokens), b)
        else:
            starts = torch.randint(0, len(train_ids) - 64, (8,), generator=g)
            bx = torch.stack([train_ids[int(i) : int(i) + 64] for i in starts])
            loss = next_token_loss(m(bx), bx)
        loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    elapsed = time.perf_counter() - t0
    m.eval(); eg = torch.Generator().manual_seed(990000 + seed); vals = []
    with torch.no_grad():
        for _ in range(12):
            if task == "distractor_16":
                eb = unique_associative(12, 4, 16, 12, vocab, eg); vals.append(answer_accuracy(m(eb.tokens), eb))
            elif task == "long_assoc_64":
                eb = unique_associative(12, 4, 4, 64, vocab, eg); vals.append(answer_accuracy(m(eb.tokens), eb))
            elif task == "collision_base":
                eb = unique_associative(12, 4, 4, 8, vocab, eg, collision=True); vals.append(answer_accuracy(m(eb.tokens), eb))
            else:
                starts = torch.randint(0, len(val_ids) - 64, (8,), generator=eg)
                vx = torch.stack([val_ids[int(i) : int(i) + 64] for i in starts])
                vals.append(float(next_token_loss(m(vx), vx)))
    row = {"ablation": name, "task": task, "seed": seed, "params": parameter_count(m), "seconds": round(elapsed, 2), "metric": round(sum(vals) / len(vals), 4)}
    del m, opt; gc.collect()
    return row


def run_ood_generalization() -> List[dict]:
    """Phase IX-M: Train PRAXIS-V2 & GQA on (records=4, dist=4, d=8), evaluate OOD on:
    (a) unseen distractors=16, (b) unseen distance=32, (c) unseen records=6, (d) noisy/corrupted prefix."""
    from src.baseline.gqa_model import GQAConfig, GQATransformer
    rows = []
    for kind in ("gqa", "praxis_v2"):
        for seed in (0, 1):
            torch.set_num_threads(2); random.seed(seed); torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
            m = GQATransformer(GQAConfig(vocab_size=64, d_model=32, layers=4, query_heads=4, kv_heads=1, ffn_hidden=64, max_context=256)) if kind == "gqa" else make_ablation_v2("v2_complete", vocab=64)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
            m.train()
            for _ in range(800):
                opt.zero_grad(set_to_none=True)
                b = unique_associative(12, 4, 4, 8, 64, g)
                loss = answer_loss(m(b.tokens), b); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            m.eval(); eg = torch.Generator().manual_seed(995000 + seed)
            with torch.no_grad():
                for cond_name, rec, dist, qd, corrupt in [
                    ("in_dist_4_4_8", 4, 4, 8, False),
                    ("ood_distractors_16", 4, 16, 8, False),
                    ("ood_distance_32", 4, 4, 32, False),
                    ("ood_records_6", 6, 4, 8, False),
                    ("ood_noisy_prefix", 4, 4, 8, True),
                ]:
                    accs = []
                    for _ in range(16):
                        eb = unique_associative(12, rec, dist, qd, 64, eg)
                        toks = eb.tokens.clone()
                        if corrupt:
                            # Corrupt 2 random filler tokens inside middle gap
                            toks[:, 14:16] = torch.randint(4, 64, (12, 2), generator=eg)
                        accs.append(answer_accuracy(m(toks), eb))
                    rows.append({"model": kind, "seed": seed, "condition": cond_name, "eval_acc": round(sum(accs) / len(accs), 4)})
            del m, opt; gc.collect()
    return rows


def main() -> None:
    out_dir = PIX / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = MINKTokenizerAdapter()
    ids = tok.encode(load_mink_technical_texts(max_chars=100_000))
    split = int(0.8 * len(ids))
    train_ids = torch.tensor(ids[:split], dtype=torch.long)
    val_ids = torch.tensor(ids[split:], dtype=torch.long)

    out_i = out_dir / "phase9i_hard_ablations.csv"
    fields_i = ["ablation", "task", "seed", "params", "seconds", "metric"]
    rows = []
    ablations = ["v2_complete", "kram0_v1_schedule", "no_kram_onorm", "no_kram_out_gate", "no_key_ctx", "no_qk_norm", "no_kram_all_shared", "no_shared_kv_1_anchor", "chunk_4", "chunk_32", "anchor_diff_gate"]
    for task in ("distractor_16", "long_assoc_64", "collision_base", "mink_lm"):
        for ab in ablations:
            for seed in (0, 1):
                r = run_ablation(ab, task, seed, train_ids=train_ids, val_ids=val_ids)
                rows.append(r)
                write_csv_incremental(out_i, r, fields_i, reset=(len(rows) == 1))
                print(json.dumps(r), flush=True)

    ood_rows = run_ood_generalization()
    with (out_dir / "phase9m_ood_generalization.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ood_rows[0].keys())); w.writeheader(); w.writerows(ood_rows)
    print("Saved Phase IX-I ablations and Phase IX-M OOD generalization", flush=True)


if __name__ == "__main__":
    main()
