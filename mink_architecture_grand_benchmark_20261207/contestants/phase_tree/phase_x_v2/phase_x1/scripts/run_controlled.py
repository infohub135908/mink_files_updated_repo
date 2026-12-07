"""CPU-scaled, fixed-protocol Phase X.1 V2/V3 gate comparison.

Every variant begins from the identical frozen-V2 weight tensor.  V3 adds four
gamma scalars (one per head); that 0.01% overhead is reported rather than
silently treated as exact equality.  Training samples and held-out samples are
generated from fixed independent RNG streams.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
from pathlib import Path
import random
import sys
import time

import torch
import torch.nn.functional as F

PHASE1 = Path(__file__).resolve().parents[1]
PHASE = PHASE1.parents[0]
ROOT = PHASE.parents[0]
sys.path.insert(0, str(ROOT))

def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

v3m = load("phase_x1_v3", PHASE / "src" / "praxis_v3.py")
bm = load("phase_x1_bench", ROOT / "phase_x" / "src" / "phase_x_benchmarks.py")
from phase_ix.src.praxis_v2 import PRAXISV2Config, PRAXISV2Model

V3Config, V3Model = v3m.PRAXISV3Config, v3m.PRAXISV3Model

SEEDS = (101, 202, 303)
VARIANTS = {"v2_frozen": None, "v3_gamma_0": 0.0, "v3_gamma_025": 0.25, "v3_gamma_1": 1.0}
STEPS, BATCH, VOCAB = 80, 4, 320

def cfg(cls):
    return cls(vocab_size=VOCAB, d_model=32, layers=4, query_heads=4, kv_heads=1,
               ffn_hidden=42, ffn_hidden_shared=45, ctx_rank=16, chunk_size=16,
               max_context=1400, backend="math")

def build(variant: str, seed: int):
    random.seed(seed); torch.manual_seed(seed)
    base = PRAXISV2Model(cfg(PRAXISV2Config))
    if variant == "v2_frozen":
        return base
    model = V3Model(cfg(V3Config))
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and missing == ["blocks.2.confidence_gain", "blocks.3.confidence_gain"]
    for block in model.blocks:
        if hasattr(block, "confidence_gain"):
            block.confidence_gain.data.fill_(VARIANTS[variant])
    return model

def get_batch(task: str, gen: torch.Generator, train: bool, level: int | None = None):
    if task == "distractor":
        d = level if level is not None else int(torch.randint(16, 65, (1,), generator=gen))
        return bm.adversarial_distractor_batch(BATCH, 1, d, 0, 24, VOCAB, gen)
    if task == "long":
        d = level if level is not None else int(torch.randint(64, 257, (1,), generator=gen))
        return bm.adversarial_distractor_batch(BATCH, 1, 4, 0, d, VOCAB, gen)
    hops = 2 if task == "two_hop" else 3
    return bm.multihop_graph_batch(BATCH, hops, chains=3 if hops == 2 else 2,
                                  distractors=6, vocab=VOCAB, g=gen,
                                  edge_parity=0 if train else 1)

def fit(model, task: str, seed: int):
    gen = torch.Generator().manual_seed(10_000 + seed)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    model.train(); start = time.perf_counter()
    for step in range(STEPS):
        b = get_batch(task, gen, train=True)
        opt.zero_grad(set_to_none=True)
        logits = model(b.tokens)
        loss = F.cross_entropy(logits[torch.arange(BATCH), b.answer_positions], b.answers)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    return time.perf_counter() - start

def evaluate(model, task: str, seed: int, level: int):
    gen = torch.Generator().manual_seed(900_000 + seed * 100 + level + (0 if task == "distractor" else 10_000))
    model.eval(); correct = total = 0; margins=[]; raw=[]; gates=[]
    with torch.no_grad():
        for _ in range(8):
            b = get_batch(task, gen, train=False, level=level)
            logits = model(b.tokens); sel = logits[torch.arange(BATCH), b.answer_positions]
            pred = sel.argmax(-1); correct += int((pred == b.answers).sum()); total += BATCH
            answer = sel.gather(1, b.answers[:, None]).squeeze(1)
            other = sel.clone(); other.scatter_(1, b.answers[:, None], float("-inf"))
            margins.extend((answer - other.max(-1).values).tolist())
            for block in model.blocks:
                if hasattr(block, "last_raw_read_rms"):
                    raw.extend(block.last_raw_read_rms.flatten().tolist())
                    gates.extend(block.last_gate.flatten().tolist())
    return {"accuracy": correct / total, "margin": sum(margins)/len(margins),
            "raw_read_rms": sum(raw)/len(raw) if raw else "", "gate": sum(gates)/len(gates) if gates else "",
            "gate_sat_low": sum(x < .05 for x in gates)/len(gates) if gates else "", "gate_sat_high": sum(x > .95 for x in gates)/len(gates) if gates else ""}

def main():
    out = PHASE1 / "results" / "controlled_results.csv"; out.parent.mkdir(exist_ok=True)
    fields = ["variant","task","seed","level","steps","batch","params","seconds","accuracy","margin","raw_read_rms","gate","gate_sat_low","gate_sat_high"]
    rows=[]
    ladders = {"distractor": (16,32,64,96,128), "long": (64,128,256,512,1024), "two_hop": (2,), "three_hop": (3,)}
    for task, levels in ladders.items():
        for variant in VARIANTS:
            for seed in SEEDS:
                model=build(variant, seed); elapsed=fit(model, task, seed); params=sum(p.numel() for p in model.parameters())
                for level in levels:
                    r={"variant":variant,"task":task,"seed":seed,"level":level,"steps":STEPS,"batch":BATCH,"params":params,"seconds":round(elapsed,3)}
                    r.update({k:(round(v,6) if isinstance(v,float) else v) for k,v in evaluate(model,task,seed,level).items()}); rows.append(r)
                    print(json.dumps(r), flush=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    (PHASE1 / "results" / "protocol.json").write_text(json.dumps({"seeds":SEEDS,"variants":VARIANTS,"steps":STEPS,"batch":BATCH,"vocab":VOCAB,"held_out_graph_edge_parity":1},indent=2),encoding="utf-8")

if __name__ == "__main__": main()
