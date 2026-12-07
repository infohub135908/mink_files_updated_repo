"""Phase X-K Fast One-Factor Diagnostic Probe Matrix (`H-01` .. `H-07`).

Tests isolated hypotheses on:
  1. distractor_64 & distractor_128 (with adversarial decoy records!)
  2. long_assoc_128 (with answer-only supervision)
  3. mink_lm_T64 (V1 vs V2 LM gap closure)
  4. cold two_hop & three_hop (architecture routing / warmup / iterative read)
  5. fixed_conditional (2-tap KeyContext)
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
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
PX = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline.retrieval_tasks import answer_accuracy, answer_loss, unique_associative
from src.model.config import PRAXISConfig
from src.model.praxis_model import PRAXISModel, next_token_loss, parameter_count
from src.operations.kram_ops import RMSNorm, SwiGLU, apply_rope
from src.utilities.tokenizer_adapter import MINKTokenizerAdapter
from phase_ix.scripts.phase9d_language_modeling import build_domain_splits, eval_split
from phase_ix.src.csv_utils import write_csv_incremental
from phase_ix.src.praxis_v2 import AnchorGQABlockV2, KRAMBlockV2, PRAXISV2Config, PRAXISV2Model
from phase_x.src.candidate_blocks.ops_v3 import MultiTapKeyContext, SoftBoundedRMSNorm
from phase_x.src.phase_x_benchmarks import (
    adversarial_distractor_batch,
    fixed_conditional_batch,
    multihop_graph_batch,
)
from phase_x.src.reference_implementations.kram_generalized import chunk_kram_generalized


class ProbeBlockKRAM(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_hidden: int,
        ctx_rank: int,
        chunk_size: int = 16,
        norm_mode: str = "rms_ugate",  # rms_ugate | soft_none | soft_egate | raw_none
        res_scale_init: float = 0.25,
        write_bias: float = 0.0,
        timescale_spectrum: bool = False,
        decoupled_ew: bool = False,
        ctx_taps: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.chunk_size = chunk_size
        self.norm_mode = norm_mode
        self.decoupled_ew = decoupled_ew

        self.n1 = RMSNorm(d_model)
        self.ctx = MultiTapKeyContext(d_model, d_model, d_model, rank=ctx_rank, taps=ctx_taps)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.decay = nn.Linear(d_model, num_heads, bias=True)
        self.write = nn.Linear(d_model, num_heads, bias=True)
        self.erase = nn.Linear(d_model, num_heads, bias=True) if decoupled_ew else None

        if timescale_spectrum:
            biases = torch.linspace(0.5, 4.8, num_heads)
            self.decay.bias.data.copy_(biases)
        else:
            nn.init.constant_(self.decay.bias, 2.0)
        nn.init.constant_(self.write.bias, write_bias)
        if self.erase is not None:
            nn.init.constant_(self.erase.bias, write_bias)

        self.q_scale = nn.Parameter(torch.full((num_heads, 1), 1.5))
        if norm_mode == "rms_ugate":
            self.o_norm = RMSNorm(self.head_dim)
            self.out_gate = nn.Linear(d_model, num_heads, bias=True)
            nn.init.constant_(self.out_gate.bias, 0.0)
        elif norm_mode == "soft_none":
            self.o_norm = SoftBoundedRMSNorm(self.head_dim)
            self.out_gate = None
        elif norm_mode == "soft_egate":
            self.o_norm = SoftBoundedRMSNorm(self.head_dim)
            # Energy-aware gate: looks at u AND per-head read rms
            self.out_gate = nn.Linear(d_model, num_heads, bias=True)
            nn.init.constant_(self.out_gate.bias, 1.0)
            self.energy_w = nn.Parameter(torch.full((num_heads,), 1.0))
        else:
            self.o_norm = None
            self.out_gate = None

        self.res_scale = nn.Parameter(torch.full((1, 1, d_model), res_scale_init))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.n2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h, dh = self.num_heads, self.head_dim
        u = self.n1(x)
        dq, dk, _ = self.ctx(u)
        qr, kr, vr = self.qkv(u).chunk(3, dim=-1)
        q = F.normalize((qr + dq).view(b, t, h, dh), dim=-1) * self.q_scale.view(1, 1, h, 1)
        k = F.normalize((kr + dk).view(b, t, h, dh), dim=-1)
        v = vr.view(b, t, h, dh)
        alpha = torch.sigmoid(self.decay(u))
        bw = torch.sigmoid(self.write(u))
        be = torch.sigmoid(self.erase(u)) if self.erase is not None else bw
        y, _ = chunk_kram_generalized(q, k, v, alpha, bw, beta_erase=be, chunk_size=self.chunk_size)

        if self.norm_mode == "rms_ugate":
            y = self.o_norm(y) * torch.sigmoid(self.out_gate(u)).unsqueeze(-1)
        elif self.norm_mode == "soft_none":
            y = self.o_norm(y)
        elif self.norm_mode == "soft_egate":
            read_rms = y.float().square().mean(-1).add(1e-8).sqrt()  # [B, T, H]
            gate = torch.sigmoid(self.out_gate(u) + self.energy_w.view(1, 1, h) * torch.log1p(read_rms))
            y = self.o_norm(y) * gate.unsqueeze(-1)

        x = x + self.res_scale * self.out_proj(y.reshape(b, t, d))
        x = x + self.ffn(self.n2(x))
        return x


class ProbeAnchor(nn.Module):
    def __init__(
        self,
        d_model: int,
        hq: int,
        hkv: int,
        ffn_hidden: int,
        ctx_rank: int,
        produce_kv: bool = True,
        logit_scale_init: float = 1.5,
        res_scale_init: float = 1.0,
        ctx_taps: int = 1,
    ) -> None:
        super().__init__()
        self.hq, self.hkv, self.dh = hq, hkv, d_model // hq
        self.produce_kv = produce_kv
        kv_dim = hkv * self.dh
        self.n1 = RMSNorm(d_model)
        self.ctx = MultiTapKeyContext(d_model, d_model, kv_dim if produce_kv else None, rank=ctx_rank, taps=ctx_taps)
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.dh)
        if produce_kv:
            self.k = nn.Linear(d_model, kv_dim, bias=False)
            self.v = nn.Linear(d_model, kv_dim, bias=False)
            self.k_norm = RMSNorm(self.dh)
        self.logit_scale = nn.Parameter(torch.full((hq, 1, 1), logit_scale_init))
        self.o = nn.Linear(d_model, d_model, bias=False)
        self.res_scale = nn.Parameter(torch.full((1, 1, d_model), res_scale_init))
        self.ffn_scale = nn.Parameter(torch.full((1, 1, d_model), res_scale_init))
        self.n2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_hidden)

    def forward(self, x: torch.Tensor, shared_kv=None):
        b, t, d = x.shape
        u = self.n1(x)
        dq, dk, _ = self.ctx(u)
        pos = torch.arange(t, device=x.device)
        q = self.q_norm(apply_rope((self.q(u) + dq).view(b, t, self.hq, self.dh), pos))
        if self.produce_kv:
            k = self.k_norm(apply_rope((self.k(u) + dk).view(b, t, self.hkv, self.dh), pos))
            v = self.v(u).view(b, t, self.hkv, self.dh)
            shared_kv = (k, v)
        else:
            k, v = shared_kv
        rep = self.hq // self.hkv
        kr = k.repeat_interleave(rep, dim=2)
        vr = v.repeat_interleave(rep, dim=2)
        scores = torch.einsum("bthd,bshd->bhts", q, kr) * (self.dh ** -0.5) * self.logit_scale.exp().view(1, self.hq, 1, 1)
        mask = torch.ones(t, t, device=x.device, dtype=torch.bool).tril()
        y = torch.einsum("bhts,bshd->bthd", scores.masked_fill(~mask[None, None], float("-inf")).softmax(-1), vr)
        x = x + self.res_scale * self.o(y.reshape(b, t, d))
        x = x + self.ffn_scale * self.ffn(self.n2(x))
        return x, shared_kv


class ProbeModel(nn.Module):
    def __init__(
        self,
        vocab: int,
        d_model: int,
        ffn: int,
        ffn_sh: int,
        ctx_rank: int,
        schedule=("anchor_kv", "anchor_shared", "kram", "kram"),
        anchor_res_scale: float = 1.0,
        logit_scale_init: float = 1.5,
        kram_norm_mode: str = "rms_ugate",
        kram_res_scale: float = 0.25,
        write_bias: float = 0.0,
        timescale_spectrum: bool = False,
        decoupled_ew: bool = False,
        ctx_taps: int = 1,
        loop_iters: int = 1,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab, d_model)
        self.loop_iters = loop_iters
        self.blocks = nn.ModuleList()
        for kind in schedule:
            if kind in ("anchor_kv", "anchor_shared"):
                self.blocks.append(
                    ProbeAnchor(
                        d_model, 4, 1, ffn if kind == "anchor_kv" else ffn_sh, ctx_rank,
                        produce_kv=(kind == "anchor_kv"), logit_scale_init=logit_scale_init,
                        res_scale_init=anchor_res_scale, ctx_taps=ctx_taps,
                    )
                )
            else:
                self.blocks.append(
                    ProbeBlockKRAM(
                        d_model, 4, ffn, ctx_rank, chunk_size=16,
                        norm_mode=kram_norm_mode, res_scale_init=kram_res_scale,
                        write_bias=write_bias, timescale_spectrum=timescale_spectrum,
                        decoupled_ew=decoupled_ew, ctx_taps=ctx_taps,
                    )
                )
        self.norm = RMSNorm(d_model)
        nn.init.normal_(self.embedding.weight, 0.0, d_model ** -0.5)
        for n, m in self.named_modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embedding(tokens)
        for _ in range(self.loop_iters):
            skv = None
            for blk in self.blocks:
                if isinstance(blk, ProbeAnchor):
                    x, skv = blk(x, shared_kv=skv)
                else:
                    x = blk(x)
        return F.linear(self.norm(x), self.embedding.weight)


def cosine_warmup_lr(step: int, total: int, max_lr: float, warmup: int = 80) -> float:
    if warmup > 0 and step <= warmup:
        return max_lr * step / warmup
    p = min(max((step - warmup) / max(1, total - warmup), 0.0), 1.0)
    return 0.1 * max_lr + 0.5 * 0.9 * max_lr * (1.0 + __import__("math").cos(3.141592653589793 * p))


def run_probe_retrieval(label: str, kwargs: dict, task: str, seed: int, use_warmup: bool = True) -> dict:
    torch.set_num_threads(4)
    random.seed(seed); torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    vocab = 128 if task == "adv_decoy_32" else 80
    m = ProbeModel(vocab=vocab, d_model=32, ffn=42, ffn_sh=45, ctx_rank=16, **kwargs)
    steps = {"adv_decoy_32": 800, "long_assoc_128": 800, "two_hop": 1100, "conditional": 800}[task]
    batch = 12
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)

    def _make(gen):
        if task == "adv_decoy_32":
            return adversarial_distractor_batch(batch, records=4, decoy_pairs=32, extra_filler=8, query_distance=16, vocab=vocab, g=gen)
        if task == "long_assoc_128":
            return adversarial_distractor_batch(batch, records=4, decoy_pairs=0, extra_filler=0, query_distance=128, vocab=vocab, g=gen)
        if task == "two_hop":
            return multihop_graph_batch(batch, hops=2, chains=3, distractors=6, vocab=vocab, g=gen)
        return fixed_conditional_batch(batch, pairs=4, distractors=6, vocab=vocab, g=gen)

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        m.train()
        if use_warmup:
            lr = cosine_warmup_lr(step, steps, 3e-3, warmup=80)
            for pg in opt.param_groups:
                pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        b = _make(g)
        logits = m(b.tokens)
        loss = F.cross_entropy(logits[torch.arange(batch), b.answer_positions], b.answers)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    el = time.perf_counter() - t0
    m.eval(); eg = torch.Generator().manual_seed(940000 + seed)
    cor, tot = 0, 0
    with torch.no_grad():
        for _ in range(16):
            eb = _make(eg)
            pred = m(eb.tokens)[torch.arange(batch), eb.answer_positions].argmax(-1)
            cor += int((pred == eb.answers).sum()); tot += batch
    np = parameter_count(m)
    del m, opt; gc.collect()
    return {"probe": label, "task": task, "seed": seed, "params": np, "seconds": round(el, 2), "metric": round(cor / tot, 4)}


def run_probe_lm(label: str, kwargs: dict, seed: int, data: dict) -> dict:
    torch.set_num_threads(4)
    random.seed(seed); torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    m = ProbeModel(vocab=512, d_model=64, ffn=96, ffn_sh=102, ctx_rank=24, **kwargs)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
    train_ids = data["train_ids"]
    t0 = time.perf_counter()
    m.train()
    for step in range(1, 401):
        lr = cosine_warmup_lr(step, 400, 3e-3, warmup=20)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        starts = torch.randint(0, len(train_ids) - 64, (8,), generator=g)
        bx = torch.stack([train_ids[int(i) : int(i) + 64] for i in starts])
        loss = next_token_loss(m(bx), bx); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    el = time.perf_counter() - t0
    vid = (eval_split(m, data["val_in_domain"]["go"], 64, 1001) + eval_split(m, data["val_in_domain"]["javascript"], 64, 1002) + eval_split(m, data["val_in_domain"]["python"], 64, 1003)) / 3.0
    vrust = eval_split(m, data["val_ood_rust"], 64, 1004)
    np = parameter_count(m)
    del m, opt; gc.collect()
    return {"probe": label, "task": "mink_lm", "seed": seed, "params": np, "seconds": round(el, 2), "metric": round(vid, 4), "val_ood_rust": round(vrust, 4)}


def main() -> None:
    stage = int(sys.argv[sys.argv.index("--stage") + 1]) if "--stage" in sys.argv else 0
    out_csv = PX / "experiments" / "results" / "probe_hypotheses.csv"
    fields = ["probe", "task", "seed", "params", "seconds", "metric", "val_ood_rust"]
    tok = MINKTokenizerAdapter()
    data = build_domain_splits(tok)
    rows = []

    stage1 = [
        ("0a_v2_nowarmup", dict(), False),
        ("0b_v2_warmup", dict(), True),
        ("1_soft_none_wb05_rs05", dict(kram_norm_mode="soft_none", kram_res_scale=0.5, write_bias=0.5), True),
        ("2_soft_egate_wb05_rs05", dict(kram_norm_mode="soft_egate", kram_res_scale=0.5, write_bias=0.5), True),
        ("3_timescale_soft_egate", dict(kram_norm_mode="soft_egate", kram_res_scale=0.5, write_bias=0.5, timescale_spectrum=True), True),
        ("4_decoupled_ew_timescale", dict(kram_norm_mode="soft_egate", kram_res_scale=0.5, write_bias=0.5, timescale_spectrum=True, decoupled_ew=True), True),
    ]
    stage2 = [
        ("5_anchor_res05_damped", dict(anchor_res_scale=0.5, kram_norm_mode="soft_egate", kram_res_scale=0.5, write_bias=0.5, timescale_spectrum=True), True),
        ("6_2tap_key_ctx", dict(kram_norm_mode="soft_egate", kram_res_scale=0.5, write_bias=0.5, timescale_spectrum=True, ctx_taps=2), True),
        ("7_loop2_aksk_refinement", dict(schedule=("anchor_kv", "kram", "anchor_shared", "kram"), kram_norm_mode="soft_egate", kram_res_scale=0.5, write_bias=0.5, timescale_spectrum=True, loop_iters=2), True),
        ("8_a_k_a_k_schedule", dict(schedule=("anchor_kv", "kram", "anchor_kv", "kram"), kram_norm_mode="soft_egate", kram_res_scale=0.5, write_bias=0.5, timescale_spectrum=True), True),
    ]
    probes = stage1 if stage == 1 else (stage2 if stage == 2 else stage1 + stage2)
    reset_first = not out_csv.exists()
    for label, kw, warm in probes:
        for task in ("adv_decoy_32", "long_assoc_128", "two_hop", "conditional"):
            for seed in (0, 1):
                r = run_probe_retrieval(label, kw, task, seed, use_warmup=warm)
                rows.append(r); write_csv_incremental(out_csv, r, fields, reset=(reset_first and len(rows) == 1))
                print(json.dumps(r), flush=True)
        for seed in (0, 1):
            r = run_probe_lm(label, kw, seed, data)
            rows.append(r); write_csv_incremental(out_csv, r, fields, reset=False)
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
