"""Phase IX-C: Advanced Associative and Compositional Reasoning Benchmarks.

Implements strictly randomized, disjoint-train/test tasks:
  1. two_hop_chain       : [k1->k2, ..., k2->v_ans, ..., QUERY, k1 -> v_ans]
  2. three_hop_chain     : [k1->k2, k2->k3, k3->v_ans, ..., QUERY, k1 -> v_ans]
  3. temporal_override   : multiple writes to same key across distractors -> newest wins
  4. conditional_assoc   : [MODE_A/B, k->vA, k->vB, ..., QUERY, MODE_X, k -> vX]
  5. distractor_multihop : 2-hop chain with competing distractor chains
  6. variable_order_recall: [k0 v0, k1 v1, k2 v2, ..., QUERY, k2, k0 -> v2, v0]
"""
from __future__ import annotations

import csv
import gc
import json
from pathlib import Path
import random
import sys
import time
from typing import List, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
PIX = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline.gqa_model import GQAConfig, GQATransformer
from src.model.config import praxis_tiny_config
from src.model.praxis_model import PRAXISModel
from phase_ix.src.csv_utils import write_csv_incremental
from phase_ix.src.praxis_v2 import PRAXISV2Config, PRAXISV2Model

PAD, QUERY, SEP, COND_A, COND_B = 0, 1, 2, 3, 4


def gen_multihop(batch: int, hops: int, chains: int, distractors: int, vocab: int, g: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Disjoint-hop chain retrieval: e.g. 2-hop k1->k2, k2->val; query k1 -> predict val."""
    # Partition IDs 5..vocab-1 into per-hop disjoint pools so hops never collide accidentally
    pool_size = (vocab - 5) // (hops + 1)
    assert pool_size >= chains + 2
    rows, pos, ans = [], [], []
    for _ in range(batch):
        pools = [torch.randperm(pool_size, generator=g)[:chains] + 5 + h * pool_size for h in range(hops + 1)]
        recs = []
        for c in range(chains):
            for h in range(hops):
                recs.extend([int(pools[h][c]), int(pools[h + 1][c]), SEP])
        # Shuffle record triples so chain order isn't trivial!
        triples = [recs[3 * i : 3 * i + 3] for i in range(len(recs) // 3)]
        perm = torch.randperm(len(triples), generator=g).tolist()
        flat_recs = [tok for idx in perm for tok in triples[idx]]
        filler = torch.randint(5, vocab, (distractors,), generator=g)
        # Keep filler from forming exact valid key-pair confusion by restricting filler to final pool or random non-chain tokens
        used = set(tok for p in pools for tok in p.tolist())
        safe_filler = [t for t in range(5, vocab) if t not in used]
        f_idx = torch.randint(len(safe_filler), (distractors,), generator=g)
        f_toks = [safe_filler[int(i)] for i in f_idx]
        target_chain = int(torch.randint(chains, (1,), generator=g))
        q_key = int(pools[0][target_chain])
        target_val = int(pools[hops][target_chain])
        row = flat_recs + f_toks + [QUERY, q_key, target_val]
        rows.append(row)
        pos.append(len(row) - 2)
        ans.append(target_val)
    return torch.tensor(rows, dtype=torch.long), torch.tensor(pos, dtype=torch.long), torch.tensor(ans, dtype=torch.long)


def gen_conditional(batch: int, pairs: int, distractors: int, vocab: int, g: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Conditional retrieval: record is [COND_A/B, key, val, SEP]; query is [QUERY, COND_X, key -> val]."""
    rows, pos, ans = [], [], []
    half_v = (vocab - 5) // 2
    for _ in range(batch):
        keys = torch.randperm(half_v, generator=g)[:pairs] + 5
        vals_a = torch.randperm(half_v, generator=g)[:pairs] + 5 + half_v
        vals_b = torch.randperm(half_v, generator=g)[:pairs] + 5 + half_v
        recs = []
        for i in range(pairs):
            recs.append([COND_A, int(keys[i]), int(vals_a[i]), SEP])
            recs.append([COND_B, int(keys[i]), int(vals_b[i]), SEP])
        perm = torch.randperm(len(recs), generator=g).tolist()
        flat = [t for idx in perm for t in recs[idx]]
        used = set(keys.tolist()) | set(vals_a.tolist()) | set(vals_b.tolist())
        safe = [t for t in range(5, vocab) if t not in used]
        f_toks = [safe[int(i)] for i in torch.randint(len(safe), (distractors,), generator=g)]
        pick_k = int(torch.randint(pairs, (1,), generator=g))
        pick_c = COND_A if int(torch.randint(2, (1,), generator=g)) == 0 else COND_B
        t_val = int(vals_a[pick_k] if pick_c == COND_A else vals_b[pick_k])
        row = flat + f_toks + [QUERY, pick_c, int(keys[pick_k]), t_val]
        rows.append(row)
        pos.append(len(row) - 2)
        ans.append(t_val)
    return torch.tensor(rows, dtype=torch.long), torch.tensor(pos, dtype=torch.long), torch.tensor(ans, dtype=torch.long)


def gen_temporal_override(batch: int, records: int, distractors: int, vocab: int, g: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repeated key updates separated by distractors; latest preceding write wins."""
    rows, pos, ans = [], [], []
    half_v = (vocab - 5) // 2
    for _ in range(batch):
        keys = torch.randperm(8, generator=g)[:records] + 5
        vals = torch.randperm(half_v, generator=g)[: records + 2] + 5 + half_v
        target_k = int(keys[0])
        old_v, new_v = int(vals[0]), int(vals[-1])
        used = set(keys.tolist()) | set(vals.tolist())
        safe = [t for t in range(5, vocab) if t not in used]
        d_mid = [safe[int(i)] for i in torch.randint(len(safe), (distractors // 2,), generator=g)]
        d_end = [safe[int(i)] for i in torch.randint(len(safe), (distractors - distractors // 2,), generator=g)]
        prefix = [target_k, old_v, SEP]
        for i in range(1, records):
            prefix.extend([int(keys[i]), int(vals[i]), SEP])
        # Overwrite target_k with new_v after mid distractors!
        row = prefix + d_mid + [target_k, new_v, SEP] + d_end + [QUERY, target_k, new_v]
        rows.append(row)
        pos.append(len(row) - 2)
        ans.append(new_v)
    return torch.tensor(rows, dtype=torch.long), torch.tensor(pos, dtype=torch.long), torch.tensor(ans, dtype=torch.long)


def gen_variable_order_recall(batch: int, records: int, distractors: int, vocab: int, g: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Store (k_i, v_i, SEP); query asks for two keys in randomized order [QUERY, k_a, k_b -> v_a, v_b]."""
    rows, pos_list, ans_list = [], [], []
    half_v = (vocab - 5) // 2
    for _ in range(batch):
        keys = torch.randperm(half_v, generator=g)[:records] + 5
        vals = torch.randperm(half_v, generator=g)[:records] + 5 + half_v
        recs = []
        for i in range(records):
            recs.extend([int(keys[i]), int(vals[i]), SEP])
        used = set(keys.tolist()) | set(vals.tolist())
        safe = [t for t in range(5, vocab) if t not in used]
        f_toks = [safe[int(i)] for i in torch.randint(len(safe), (distractors,), generator=g)]
        order = torch.randperm(records, generator=g)[:2]
        ka, kb = int(keys[order[0]]), int(keys[order[1]])
        va, vb = int(vals[order[0]]), int(vals[order[1]])
        # Supervise at ka -> va, and at va -> vb? Better: [QUERY, ka, kb, va, vb] -> pos(kb) predicts va, pos(va) predicts vb!
        row = recs + f_toks + [QUERY, ka, kb, va, vb]
        rows.append(row)
        pos_list.append([len(row) - 3, len(row) - 2])
        ans_list.append([va, vb])
    return torch.tensor(rows, dtype=torch.long), torch.tensor(pos_list, dtype=torch.long), torch.tensor(ans_list, dtype=torch.long)


def build_model(kind: str, vocab: int = 80):
    if kind == "gqa":
        return GQATransformer(GQAConfig(vocab_size=vocab, d_model=32, layers=4, query_heads=4, kv_heads=1, ffn_hidden=64, max_context=256, backend="math"))
    if kind == "praxis":
        return PRAXISModel(praxis_tiny_config(vocab_size=vocab, max_context=256))
    if kind == "praxis_v2":
        return PRAXISV2Model(PRAXISV2Config(vocab_size=vocab, d_model=32, layers=4, query_heads=4, kv_heads=1, ffn_hidden=42, ffn_hidden_shared=45, ctx_rank=16, chunk_size=16, max_context=256))
    raise ValueError(kind)


def run_task(kind: str, task_name: str, seed: int, steps: int = 1000, batch: int = 12) -> dict:
    torch.set_num_threads(2)
    random.seed(seed)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    vocab = 80
    m = build_model(kind, vocab=vocab)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)

    def make_batch(gen: torch.Generator):
        if task_name == "two_hop":
            return gen_multihop(batch, hops=2, chains=3, distractors=6, vocab=vocab, g=gen)
        if task_name == "three_hop":
            return gen_multihop(batch, hops=3, chains=2, distractors=4, vocab=vocab, g=gen)
        if task_name == "distractor_two_hop":
            return gen_multihop(batch, hops=2, chains=4, distractors=16, vocab=vocab, g=gen)
        if task_name == "conditional":
            return gen_conditional(batch, pairs=3, distractors=6, vocab=vocab, g=gen)
        if task_name == "temporal_override":
            return gen_temporal_override(batch, records=4, distractors=12, vocab=vocab, g=gen)
        if task_name == "variable_order":
            return gen_variable_order_recall(batch, records=4, distractors=6, vocab=vocab, g=gen)
        raise ValueError(task_name)

    t0 = time.perf_counter()
    m.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        tok, pos, ans = make_batch(g)
        logits = m(tok)
        if pos.ndim == 1:
            sel = logits[torch.arange(batch), pos]
            loss = F.cross_entropy(sel, ans)
        else:
            sel = torch.gather(logits, 1, pos.unsqueeze(-1).expand(-1, -1, logits.shape[-1]))
            loss = F.cross_entropy(sel.reshape(-1, logits.shape[-1]), ans.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    elapsed = time.perf_counter() - t0

    m.eval()
    eg = torch.Generator().manual_seed(970000 + seed)
    accs = []
    with torch.no_grad():
        for _ in range(16):
            tok, pos, ans = make_batch(eg)
            logits = m(tok)
            if pos.ndim == 1:
                pred = logits[torch.arange(batch), pos].argmax(-1)
                accs.append(float((pred == ans).float().mean()))
            else:
                pred = torch.gather(logits, 1, pos.unsqueeze(-1).expand(-1, -1, logits.shape[-1])).argmax(-1)
                # Strict exact sequence accuracy (both positions right!)
                accs.append(float((pred == ans).all(dim=-1).float().mean()))

    row = {
        "task": task_name,
        "model": kind,
        "seed": seed,
        "steps": steps,
        "seconds": round(elapsed, 2),
        "eval_acc": round(sum(accs) / len(accs), 4),
    }
    del m, opt
    gc.collect()
    return row


def main() -> None:
    out_dir = PIX / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "phase9c_associative_reasoning.csv"
    fieldnames = ["task", "model", "seed", "steps", "seconds", "eval_acc"]
    rows = []
    tasks = [
        ("two_hop", 1000),
        ("three_hop", 1200),
        ("distractor_two_hop", 1200),
        ("conditional", 1000),
        ("temporal_override", 900),
        ("variable_order", 1000),
    ]
    for task_name, steps in tasks:
        for kind in ("gqa", "praxis", "praxis_v2"):
            for seed in (0, 1, 2):
                r = run_task(kind, task_name, seed, steps=steps)
                rows.append(r)
                write_csv_incremental(out_csv, r, fieldnames, reset=(len(rows) == 1))
                print(json.dumps(r), flush=True)

    print(f"Saved {len(rows)} rows to {out_csv}", flush=True)


if __name__ == "__main__":
    main()
