"""Targeted Fast Breakthrough Probes (~3 min):
  1. Partial RoPE (rotary_frac=0.5: 50% distance-invariant NoPE + 50% RoPE)
  2. Anchor Value Identity Residual / Direct Embedding Bypass (breaks 0.02^4 gradient death in 2-hop!)
  3. Weight-Tied Loop / A-K-A-K depth
  4. 2-Tap KeyCtx on fixed_conditional
"""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
PX = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline.gqa_model import GQAConfig, GQATransformer
from src.operations.kram_ops import RMSNorm, SwiGLU, apply_rope
from src.utilities.tokenizer_adapter import MINKTokenizerAdapter
from phase_ix.scripts.phase9d_language_modeling import build_domain_splits, eval_split
from phase_ix.src.csv_utils import write_csv_incremental
from phase_x.src.candidate_blocks.ops_v3 import MultiTapKeyContext, SoftBoundedRMSNorm
from phase_x.src.phase_x_benchmarks import (
    adversarial_distractor_batch,
    fixed_conditional_batch,
    multihop_graph_batch,
)
from phase_x.src.reference_implementations.kram_generalized import chunk_kram_generalized


def apply_partial_rope(x: torch.Tensor, positions: torch.Tensor, rotary_frac: float = 0.5) -> torch.Tensor:
    if rotary_frac >= 1.0:
        return apply_rope(x, positions)
    if rotary_frac <= 0.0:
        return x
    r_dim = max(2, int((x.shape[-1] * rotary_frac) // 2) * 2)
    return torch.cat((apply_rope(x[..., :r_dim], positions), x[..., r_dim:]), dim=-1)


class FastAnchor(nn.Module):
    def __init__(self, d_model: int, hq: int, hkv: int, ffn: int, rank: int, produce_kv: bool = True,
                 rotary_frac: float = 0.5, v_direct_mix: bool = False, anchor_res: float = 1.0, ctx_taps: int = 1):
        super().__init__()
        self.hq, self.hkv, self.dh = hq, hkv, d_model // hq
        self.produce_kv = produce_kv
        self.rotary_frac = rotary_frac
        self.v_direct_mix = v_direct_mix
        kv_dim = hkv * self.dh
        self.n1 = RMSNorm(d_model)
        self.ctx = MultiTapKeyContext(d_model, d_model, kv_dim if produce_kv else None, rank=rank, taps=ctx_taps)
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.dh)
        if produce_kv:
            self.k = nn.Linear(d_model, kv_dim, bias=False)
            self.v = nn.Linear(d_model, kv_dim, bias=False)
            self.k_norm = RMSNorm(self.dh)
        if v_direct_mix:
            # Fixed causal token-value residual pathway so gradient flows O(1) across 2+ hops from step 0
            self.v_skip_proj = nn.Linear(d_model, d_model, bias=False)
            nn.init.eye_(self.v_skip_proj.weight)
            self.v_skip_alpha = nn.Parameter(torch.full((hq, 1), 0.35))
        self.logit_scale = nn.Parameter(torch.full((hq, 1, 1), 1.5))
        self.o = nn.Linear(d_model, d_model, bias=False)
        self.res_scale = nn.Parameter(torch.full((1, 1, d_model), anchor_res))
        self.ffn_scale = nn.Parameter(torch.full((1, 1, d_model), anchor_res))
        self.n2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn)

    def forward(self, x: torch.Tensor, shared_kv=None):
        b, t, d = x.shape
        u = self.n1(x)
        dq, dk, _ = self.ctx(u)
        pos = torch.arange(t, device=x.device)
        q = self.q_norm(apply_partial_rope((self.q(u) + dq).view(b, t, self.hq, self.dh), pos, self.rotary_frac))
        if self.produce_kv:
            k = self.k_norm(apply_partial_rope((self.k(u) + dk).view(b, t, self.hkv, self.dh), pos, self.rotary_frac))
            v = self.v(u).view(b, t, self.hkv, self.dh)
            shared_kv = (k, v, u)
        else:
            k, v, u_src = shared_kv
            u_src = u_src
        if self.produce_kv:
            u_src = u

        rep = self.hq // self.hkv
        kr = k.repeat_interleave(rep, dim=2)
        vr = v.repeat_interleave(rep, dim=2)
        scores = torch.einsum("bthd,bshd->bhts", q, kr) * (self.dh ** -0.5) * self.logit_scale.exp().view(1, self.hq, 1, 1)
        mask = torch.ones(t, t, device=x.device, dtype=torch.bool).tril()
        probs = scores.masked_fill(~mask[None, None], float("-inf")).softmax(-1)
        y = torch.einsum("bhts,bshd->bthd", probs, vr).reshape(b, t, d)
        out = self.o(y)
        if self.v_direct_mix:
            # Head-weighted attention over clean input representation -> preserves key/value token identities!
            p_mean = (probs * self.v_skip_alpha.sigmoid().view(1, self.hq, 1, 1)).mean(dim=1)  # [B, T, T]
            out = out + self.v_skip_proj(torch.bmm(p_mean, u_src))
        x = x + self.res_scale * out
        x = x + self.ffn_scale * self.ffn(self.n2(x))
        return x, shared_kv


class FastKRAM(nn.Module):
    def __init__(self, d_model: int, h: int, ffn: int, rank: int, ctx_taps: int = 1):
        super().__init__()
        self.h, self.dh = h, d_model // h
        self.n1 = RMSNorm(d_model)
        self.ctx = MultiTapKeyContext(d_model, d_model, d_model, rank=rank, taps=ctx_taps)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.decay = nn.Linear(d_model, h, bias=True)
        self.decay.bias.data.copy_(torch.linspace(0.5, 4.8, h))
        self.write = nn.Linear(d_model, h, bias=True); nn.init.constant_(self.write.bias, 0.5)
        self.erase = nn.Linear(d_model, h, bias=True); nn.init.constant_(self.erase.bias, 0.5)
        self.q_scale = nn.Parameter(torch.full((h, 1), 1.5))
        self.o_norm = SoftBoundedRMSNorm(self.dh)
        self.out_gate = nn.Linear(d_model, h, bias=True); nn.init.constant_(self.out_gate.bias, 1.0)
        self.energy_w = nn.Parameter(torch.full((h,), 1.0))
        self.res_scale = nn.Parameter(torch.full((1, 1, d_model), 0.5))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.n2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h, dh = self.h, self.dh
        u = self.n1(x)
        dq, dk, _ = self.ctx(u)
        qr, kr, vr = self.qkv(u).chunk(3, dim=-1)
        q = F.normalize((qr + dq).view(b, t, h, dh), dim=-1) * self.q_scale.view(1, 1, h, 1)
        k = F.normalize((kr + dk).view(b, t, h, dh), dim=-1)
        v = vr.view(b, t, h, dh)
        a = torch.sigmoid(self.decay(u))
        bw = torch.sigmoid(self.write(u))
        be = torch.sigmoid(self.erase(u))
        y, _ = chunk_kram_generalized(q, k, v, a, bw, beta_erase=be, chunk_size=16)
        r_rms = y.float().square().mean(-1).add(1e-8).sqrt()
        gate = torch.sigmoid(self.out_gate(u) + self.energy_w.view(1, 1, h) * torch.log1p(r_rms))
        y = self.o_norm(y) * gate.unsqueeze(-1)
        x = x + self.res_scale * self.out_proj(y.reshape(b, t, d))
        x = x + self.ffn(self.n2(x))
        return x


class FastNet(nn.Module):
    def __init__(self, vocab: int, d: int, ffn: int, ffn_sh: int, r: int,
                 sched=("anchor_kv", "anchor_shared", "kram", "kram"),
                 rotary_frac: float = 0.5, v_direct_mix: bool = False,
                 anchor_res: float = 1.0, ctx_taps: int = 1, loop_iters: int = 1):
        super().__init__()
        self.embedding = nn.Embedding(vocab, d)
        self.loop_iters = loop_iters
        self.blocks = nn.ModuleList([
            FastAnchor(d, 4, 1, ffn if k == "anchor_kv" else ffn_sh, r, produce_kv=(k == "anchor_kv"),
                       rotary_frac=rotary_frac, v_direct_mix=v_direct_mix, anchor_res=anchor_res, ctx_taps=ctx_taps)
            if k in ("anchor_kv", "anchor_shared") else FastKRAM(d, 4, ffn, r, ctx_taps=ctx_taps)
            for k in sched
        ])
        self.norm = RMSNorm(d)
        nn.init.normal_(self.embedding.weight, 0.0, d ** -0.5)
        for n, m in self.named_modules():
            if isinstance(m, nn.Linear) and "v_skip_proj" not in n:
                nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embedding(tokens)
        for _ in range(self.loop_iters):
            skv = None
            for blk in self.blocks:
                if isinstance(blk, FastAnchor):
                    x, skv = blk(x, shared_kv=skv)
                else:
                    x = blk(x)
        return F.linear(self.norm(x), self.embedding.weight)


def run_task(label: str, maker, task: str, seed: int, steps: int = 1000) -> dict:
    torch.set_num_threads(4)
    random.seed(seed); torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    vocab = 128 if task == "adv_decoy_32" else 80
    m = maker(vocab)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
    batch = 12

    def _batch(gen):
        if task == "adv_decoy_32":
            return adversarial_distractor_batch(batch, 4, 32, 8, 16, vocab, gen)
        if task == "long_assoc_128":
            return adversarial_distractor_batch(batch, 4, 0, 0, 128, vocab, gen)
        if task == "two_hop":
            return multihop_graph_batch(batch, 2, 3, 6, vocab, gen)
        if task == "three_hop":
            return multihop_graph_batch(batch, 3, 2, 4, vocab, gen)
        return fixed_conditional_batch(batch, 4, 6, vocab, gen)

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        m.train()
        lr = 3e-3 * (step / 80.0 if step <= 80 else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - 80) / max(1, steps - 80))))
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        b = _batch(g)
        logits = m(b.tokens)
        loss = F.cross_entropy(logits[torch.arange(batch), b.answer_positions], b.answers)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    el = time.perf_counter() - t0
    m.eval(); eg = torch.Generator().manual_seed(945000 + seed)
    cor, tot = 0, 0
    with torch.no_grad():
        for _ in range(16):
            eb = _batch(eg)
            pred = m(eb.tokens)[torch.arange(batch), eb.answer_positions].argmax(-1)
            cor += int((pred == eb.answers).sum()); tot += batch
    np = sum(p.numel() for p in m.parameters())
    del m, opt; gc.collect()
    return {"probe": label, "task": task, "seed": seed, "params": np, "steps": steps, "seconds": round(el, 2), "acc": round(cor / tot, 4)}


def main() -> None:
    out_csv = PX / "experiments" / "results" / "probe_breakthroughs.csv"
    fields = ["probe", "task", "seed", "params", "steps", "seconds", "acc"]
    rows = []

    candidates = [
        ("gqa_ctrl", lambda v: GQATransformer(GQAConfig(vocab_size=v, d_model=32, layers=4, query_heads=4, kv_heads=1, ffn_hidden=64, max_context=256))),
        ("p_partial_rope_05", lambda v: FastNet(v, 32, 42, 45, 16, rotary_frac=0.5)),
        ("p_partial_rope_damped", lambda v: FastNet(v, 32, 42, 45, 16, rotary_frac=0.5, anchor_res=0.6)),
        ("p_vbridge_partial_2tap", lambda v: FastNet(v, 32, 42, 45, 16, rotary_frac=0.5, v_direct_mix=True, anchor_res=0.6, ctx_taps=2)),
        ("p_vbridge_aksk_loop2", lambda v: FastNet(v, 32, 42, 45, 16, sched=("anchor_kv", "kram", "anchor_shared", "kram"), rotary_frac=0.5, v_direct_mix=True, anchor_res=0.6, ctx_taps=2, loop_iters=2)),
        ("p_vbridge_akak", lambda v: FastNet(v, 32, 42, 45, 16, sched=("anchor_kv", "kram", "anchor_kv", "kram"), rotary_frac=0.5, v_direct_mix=True, anchor_res=0.6, ctx_taps=2)),
    ]

    for label, maker in candidates:
        for task, st in [("adv_decoy_32", 1000), ("long_assoc_128", 1000), ("two_hop", 1200), ("three_hop", 1200), ("conditional", 1000)]:
            r = run_task(label, maker, task, seed=0, steps=st)
            rows.append(r); write_csv_incremental(out_csv, r, fields, reset=(len(rows) == 1))
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
