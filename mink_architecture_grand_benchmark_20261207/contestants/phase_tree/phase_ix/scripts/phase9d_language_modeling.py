"""Phase IX-D & IX-E: Language-Modeling Provenance, Multi-Domain Held-Out Eval,
Sequence-Length Sensitivity, and Parameter Scaling Experiments.

Uses ONLY MINK's native ByteBPETokenizer (byte_bpe_synthetic_v512.json) and
verified permissive non-GPL local files in D:\\code\\mink\\tokenizer\\corpus.
"""
from __future__ import annotations

import csv
import gc
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parents[2]
PIX = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline.gqa_model import GQAConfig, GQATransformer
from src.model.config import PRAXISConfig
from src.model.praxis_model import PRAXISModel, next_token_loss, parameter_count
from src.training.trainer import cosine_lr
from src.utilities.profiling import (
    current_rss_mb,
    estimate_gqa_forward_flops_per_token,
    estimate_praxis_forward_flops_per_token,
)
from src.utilities.tokenizer_adapter import MINK_FIXTURE, MINK_LICENSED_DIR, MINKTokenizerAdapter
from phase_ix.src.csv_utils import write_csv_incremental
from phase_ix.src.praxis_v2 import PRAXISV2Config, PRAXISV2Model


def build_domain_splits(tok: MINKTokenizerAdapter) -> Dict[str, object]:
    """Build verified, non-overlapping train/val splits across permissive MINK code domains."""
    domains: Dict[str, List[int]] = {}
    provenance: List[dict] = []

    def add_file(domain: str, path: Path) -> None:
        raw = path.read_text(encoding="utf-8", errors="ignore")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        ids = tok.encode(raw)
        domains.setdefault(domain, []).extend(ids)
        provenance.append({"domain": domain, "file": str(path.name), "bytes": len(raw.encode("utf-8")), "tokens": len(ids), "sha256_16": sha})

    # Permissive licensed files ONLY (excludes git/commit.c GPL-2.0)
    for dom, rels in [
        ("go", ["go/encode.go", "go/server.go"]),
        ("javascript", ["node/fs.js", "node/net.js"]),
        ("python", ["python/encoder.py", "python/tasks.py"]),
        ("rust", ["rust/map.rs", "rust/mod.rs"]),
    ]:
        for rel in rels:
            p = MINK_LICENSED_DIR / rel
            if p.exists():
                add_file(dom, p)

    # CLI/systems fixture
    if MINK_FIXTURE.exists():
        lines = [json.loads(l).get("text", "") for l in MINK_FIXTURE.read_text(encoding="utf-8").splitlines() if l.strip()]
        txt = "\n\n".join(lines)
        ids = tok.encode(txt)
        domains["cli_fixture"] = ids
        provenance.append({"domain": "cli_fixture", "file": "technical_fixture.jsonl", "bytes": len(txt.encode("utf-8")), "tokens": len(ids), "sha256_16": hashlib.sha256(MINK_FIXTURE.read_bytes()).hexdigest()[:16]})

    # Within-domain 80/20 contiguous split (zero chunk overlap) for Go + JS + Python;
    # and completely unseen Rust file held-out OOD domain evaluation!
    train_ids: List[int] = []
    val_in_domain: Dict[str, torch.Tensor] = {}
    for dom in ("go", "javascript", "python", "cli_fixture"):
        seq = domains[dom]
        cut = int(0.8 * len(seq))
        train_ids.extend(seq[:cut])
        val_in_domain[dom] = torch.tensor(seq[cut:], dtype=torch.long)

    val_ood_rust = torch.tensor(domains["rust"], dtype=torch.long)
    return {
        "provenance": provenance,
        "train_ids": torch.tensor(train_ids, dtype=torch.long),
        "val_in_domain": val_in_domain,
        "val_ood_rust": val_ood_rust,
    }


def make_scaled_model(kind: str, scale: str, max_ctx: int = 512):
    specs = {
        "tiny_180k": dict(d=64, L=4, hq=4, hkv=1, ffn_gqa=128, ffn_prx=96, ffn_sh=102, r=24),
        "small_500k": dict(d=128, L=4, hq=4, hkv=1, ffn_gqa=256, ffn_prx=200, ffn_sh=208, r=32),
        "med_1m": dict(d=192, L=8, hq=6, hkv=2, ffn_gqa=384, ffn_prx=312, ffn_sh=320, r=48),
    }[scale]
    if kind == "gqa":
        c = GQAConfig(vocab_size=512, d_model=specs["d"], layers=specs["L"], query_heads=specs["hq"], kv_heads=specs["hkv"], ffn_hidden=specs["ffn_gqa"], max_context=max_ctx, backend="math")
        return GQATransformer(c), estimate_gqa_forward_flops_per_token
    if kind == "praxis":
        c = PRAXISConfig(vocab_size=512, d_model=specs["d"], layers=specs["L"], query_heads=specs["hq"], kv_heads=specs["hkv"], ffn_hidden=specs["ffn_prx"], ffn_hidden_shared=specs["ffn_sh"], ctx_rank=specs["r"], chunk_size=16, max_context=max_ctx, backend="math")
        return PRAXISModel(c), lambda seq: estimate_praxis_forward_flops_per_token(c, seq)
    if kind == "praxis_v2":
        c = PRAXISV2Config(vocab_size=512, d_model=specs["d"], layers=specs["L"], query_heads=specs["hq"], kv_heads=specs["hkv"], ffn_hidden=specs["ffn_prx"], ffn_hidden_shared=specs["ffn_sh"], ctx_rank=specs["r"], chunk_size=16, max_context=max_ctx, backend="math")
        # Use same FLOP formula (+ tiny norm overhead)
        c_ref = PRAXISConfig(vocab_size=512, d_model=specs["d"], layers=specs["L"], query_heads=specs["hq"], kv_heads=specs["hkv"], ffn_hidden=specs["ffn_prx"], ffn_hidden_shared=specs["ffn_sh"], ctx_rank=specs["r"], chunk_size=16, max_context=max_ctx, backend="math")
        return PRAXISV2Model(c), lambda seq: estimate_praxis_forward_flops_per_token(c_ref, seq)
    raise ValueError(kind)


@torch.no_grad()
def eval_split(model, ids: torch.Tensor, seq_len: int, seed: int = 12345, n_batches: int = 8) -> float:
    if len(ids) <= seq_len + 1:
        return float("nan")
    model.eval()
    g = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(n_batches):
        starts = torch.randint(0, len(ids) - seq_len, (4,), generator=g)
        bx = torch.stack([ids[int(i) : int(i) + seq_len] for i in starts])
        losses.append(float(next_token_loss(model(bx), bx)))
    model.train()
    return sum(losses) / len(losses)


def run_lm_curve(kind: str, scale: str, seq_len: int, steps: int, seed: int, data: dict) -> List[dict]:
    torch.set_num_threads(4)
    random.seed(seed)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model, flop_fn = make_scaled_model(kind, scale, max_ctx=max(512, seq_len + 16))
    if kind == "gqa":
        fwd_tok = flop_fn(model.config, seq_len)
    else:
        fwd_tok = flop_fn(seq_len)
    n_params = parameter_count(model)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3 if scale != "tiny_180k" else 3e-3, weight_decay=0.01)
    train_ids: torch.Tensor = data["train_ids"]
    batch = 6 if scale == "tiny_180k" else (4 if scale == "small_500k" else 2)
    ckpts = {50, 150, 300, steps}

    rows = []
    toks = 0
    elapsed = 0.0
    model.train()
    for step in range(1, steps + 1):
        t0 = time.perf_counter()
        lr = cosine_lr(step - 1, steps, 2e-3 if scale != "tiny_180k" else 3e-3, 2e-4, warmup_steps=20)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        starts = torch.randint(0, len(train_ids) - seq_len, (batch,), generator=g)
        bx = torch.stack([train_ids[int(i) : int(i) + seq_len] for i in starts])
        loss = next_token_loss(model(bx), bx)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        elapsed += time.perf_counter() - t0
        toks += int(bx.numel())
        if step in ckpts:
            val_go = eval_split(model, data["val_in_domain"]["go"], seq_len, 1001)
            val_js = eval_split(model, data["val_in_domain"]["javascript"], seq_len, 1002)
            val_py = eval_split(model, data["val_in_domain"]["python"], seq_len, 1003)
            val_ood = eval_split(model, data["val_ood_rust"], seq_len, 1004)
            mean_id = (val_go + val_js + val_py) / 3.0
            row = {
                "model": kind,
                "scale": scale,
                "seed": seed,
                "params": n_params,
                "seq_len": seq_len,
                "step": step,
                "tokens_seen": toks,
                "est_gflops_fwd_bwd": round(3.0 * fwd_tok * toks / 1e9, 3),
                "elapsed_s": round(elapsed, 2),
                "rss_mb": round(current_rss_mb(), 1),
                "train_loss": round(float(loss.detach()), 4),
                "val_in_domain": round(mean_id, 4),
                "val_go": round(val_go, 4),
                "val_js": round(val_js, 4),
                "val_py": round(val_py, 4),
                "val_ood_rust": round(val_ood, 4),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    del model, opt
    gc.collect()
    return rows


def main() -> None:
    out_dir = PIX / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = MINKTokenizerAdapter()
    data = build_domain_splits(tok)
    (out_dir / "phase9d_corpus_provenance.json").write_text(
        json.dumps({"tokenizer": str(tok.artifact_path), "vocab_size": tok.vocab_size, "train_tokens": int(len(data["train_ids"])), "ood_rust_tokens": int(len(data["val_ood_rust"])), "files": data["provenance"]}, indent=2),
        encoding="utf-8",
    )
    print(f"Train tokens={len(data['train_ids'])}, OOD Rust tokens={len(data['val_ood_rust'])}", flush=True)

    out_csv = out_dir / "phase9d_lm_scaling.csv"
    fieldnames = ["model", "scale", "seed", "params", "seq_len", "step", "tokens_seen", "est_gflops_fwd_bwd", "elapsed_s", "rss_mb", "train_loss", "val_in_domain", "val_go", "val_js", "val_py", "val_ood_rust"]
    rows: List[dict] = []
    # 1. Extended 3-seed learning curves (500 steps) at T=64 on tiny_180k
    for kind in ("gqa", "praxis", "praxis_v2"):
        for seed in (0, 1, 2):
            rs = run_lm_curve(kind, "tiny_180k", seq_len=64, steps=500, seed=seed, data=data)
            for r in rs:
                rows.append(r)
                write_csv_incremental(out_csv, r, fieldnames, reset=(len(rows) == 1))

    # 2. Sequence-length sensitivity at T=128 and T=256 (small_500k, 2 seeds, 250 steps)
    for seq_len in (128, 256):
        for kind in ("gqa", "praxis", "praxis_v2"):
            for seed in (0, 1):
                rs = run_lm_curve(kind, "small_500k", seq_len=seq_len, steps=250, seed=seed, data=data)
                for r in rs:
                    rows.append(r)
                    write_csv_incremental(out_csv, r, fieldnames, reset=False)

    # 3. Parameter scaling check at med_1m (~1M+ params, 150 steps, T=128)
    for kind in ("gqa", "praxis_v2"):
        rs = run_lm_curve(kind, "med_1m", seq_len=128, steps=150, seed=0, data=data)
        for r in rs:
            rows.append(r)
            write_csv_incremental(out_csv, r, fieldnames, reset=False)

    print(f"Saved {len(rows)} rows to {out_csv}", flush=True)


if __name__ == "__main__":
    main()
