"""Phase IX Comprehensive Regression, Causality, Parity, & Stress Tests.

Complements the 28 frozen Phase VIII tests in tests/ without modifying them.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline.gqa_model import GQAConfig, GQATransformer, mink_313m_config, mink_41m_pilot_config
from src.model.config import praxis_313m_config, praxis_41m_pilot_config
from src.model.praxis_model import PRAXISModel, parameter_count
from src.operations.kram_ops import chunk_kram, sequential_kram
from phase_ix.scripts.phase9c_associative_reasoning import (
    gen_conditional,
    gen_multihop,
    gen_temporal_override,
    gen_variable_order_recall,
)
from phase_ix.scripts.phase9d_language_modeling import build_domain_splits
from phase_ix.src.praxis_v2 import KRAMBlockV2, PRAXISV2Config, PRAXISV2Model
from src.utilities.tokenizer_adapter import MINKTokenizerAdapter


def make_tiny_v2(schedule=("anchor_kv", "anchor_shared", "kram", "kram"), max_context: int = 512) -> PRAXISV2Model:
    cfg = PRAXISV2Config(
        vocab_size=64,
        d_model=32,
        layers=4,
        query_heads=4,
        kv_heads=1,
        ffn_hidden=42,
        ffn_hidden_shared=45,
        ctx_rank=16,
        chunk_size=16,
        max_context=max_context,
        schedule=schedule,
        use_kram_onorm=True,
        use_kram_out_gate=True,
    )
    return PRAXISV2Model(cfg)


@pytest.mark.parametrize("schedule", [
    ("kram", "anchor_kv", "anchor_shared", "kram"),
    ("anchor_kv", "anchor_shared", "kram", "kram"),
])
def test_v2_strict_causality_under_future_perturbations(schedule):
    torch.manual_seed(7)
    m = make_tiny_v2(schedule=schedule)
    m.eval()
    x1 = torch.randint(0, 64, (2, 48))
    x2 = x1.clone()
    x2[:, 29:] = torch.randint(0, 64, (2, 19))
    with torch.no_grad():
        y1 = m(x1)
        y2 = m(x2)
    diff = float((y1[:, :29] - y2[:, :29]).abs().max())
    assert diff < 1e-5, f"future leakage detected: {diff}"


@pytest.mark.parametrize("splits", [
    [32, 32, 32],
    [17, 15, 29, 35],
    [1] * 24,
    [70, 5, 1, 20],
    [3, 9, 25, 59],
])
def test_v2_streaming_chunk_parity(splits):
    torch.manual_seed(13)
    m = make_tiny_v2(schedule=("anchor_kv", "anchor_shared", "kram", "kram"))
    m.eval()
    t = sum(splits)
    x = torch.randint(0, 64, (2, t))
    with torch.no_grad():
        full, _ = m.forward_with_state(x, state=None)
        st = None
        chunks = []
        pos = 0
        for s in splits:
            out, st = m.forward_with_state(x[:, pos : pos + s], state=st)
            chunks.append(out)
            pos += s
        cat = torch.cat(chunks, dim=1)
    assert float((full - cat).abs().max()) < 1e-4


@pytest.mark.parametrize("seq_len,chunk_sz,dh", [(33, 8, 8), (97, 16, 16), (129, 32, 32)])
def test_kram_wy_vs_sequential_grad_and_bf16(seq_len, chunk_sz, dh):
    torch.manual_seed(seq_len + chunk_sz)
    q = F.normalize(torch.randn(2, seq_len, 4, dh, requires_grad=True), dim=-1)
    k = F.normalize(torch.randn(2, seq_len, 4, dh, requires_grad=True), dim=-1)
    v = torch.randn(2, seq_len, 4, dh, requires_grad=True)
    a = torch.sigmoid(torch.randn(2, seq_len, 4) + 2.0).detach().requires_grad_(True)
    be = torch.sigmoid(torch.randn(2, seq_len, 4)).detach().requires_grad_(True)

    ys, ss = sequential_kram(q, k, v, a, be)
    yc, sc = chunk_kram(q, k, v, a, be, chunk_size=chunk_sz)
    assert float((ys - yc).detach().abs().max()) < 1e-4
    assert float((ss - sc).detach().abs().max()) < 1e-4

    gs = torch.autograd.grad(ys.sum() + ss.sum(), [q, k, v, a, be], retain_graph=True)
    gc = torch.autograd.grad(yc.sum() + sc.sum(), [q, k, v, a, be])
    for g1, g2 in zip(gs, gc):
        assert float((g1 - g2).detach().abs().max()) < 1e-3

    yb, sb = chunk_kram(q.bfloat16(), k.bfloat16(), v.bfloat16(), a.bfloat16(), be.bfloat16(), chunk_size=chunk_sz)
    assert torch.isfinite(yb).all() and torch.isfinite(sb).all()


def test_kram_v2_initial_residual_bounded():
    torch.manual_seed(0)
    m = make_tiny_v2(schedule=("anchor_kv", "anchor_shared", "kram", "kram"))
    x = torch.randint(0, 64, (4, 64))
    h = m.embedding(x)
    # Check KRAM block index 2 boundedness wrt input norm
    blk = m.blocks[2]
    assert isinstance(blk, KRAMBlockV2)
    h_out, st = blk(h)
    delta = (h_out - h).detach().norm(dim=-1) / (h.detach().norm(dim=-1) + 1e-8)
    assert torch.isfinite(delta).all()
    assert float(delta.mean()) < 2.0
    assert torch.isfinite(st.matrix_state).all()


def test_v2_defensive_token_checks():
    m = make_tiny_v2()
    with pytest.raises(ValueError):
        m(torch.zeros((2, 513), dtype=torch.long))
    with pytest.raises(ValueError):
        m(torch.tensor([[0, 64]], dtype=torch.long))
    with pytest.raises(ValueError):
        m(torch.tensor([[-1, 0]], dtype=torch.long))
    with pytest.raises(ValueError):
        m(torch.zeros((4,), dtype=torch.long))
    with pytest.raises(ValueError):
        m(torch.zeros((2, 8), dtype=torch.float32))


def test_phase9c_reasoning_generators_integrity():
    g = torch.Generator().manual_seed(5)
    t2, p2, a2 = gen_multihop(4, hops=2, chains=3, distractors=6, vocab=80, g=g)
    assert t2.shape[0] == 4 and p2.shape == (4,) and a2.shape == (4,)
    assert int(t2.min()) >= 0 and int(t2.max()) < 80
    # Target token sits immediately after query_key position
    assert torch.equal(t2[torch.arange(4), p2 + 1], a2)

    t3, p3, a3 = gen_multihop(4, hops=3, chains=2, distractors=4, vocab=80, g=g)
    assert torch.equal(t3[torch.arange(4), p3 + 1], a3)

    tc, pc, ac = gen_conditional(4, pairs=3, distractors=6, vocab=80, g=g)
    assert torch.equal(tc[torch.arange(4), pc + 1], ac)

    tt, pt, at = gen_temporal_override(4, records=4, distractors=12, vocab=80, g=g)
    assert torch.equal(tt[torch.arange(4), pt + 1], at)

    tv, pv, av = gen_variable_order_recall(4, records=4, distractors=6, vocab=80, g=g)
    assert pv.shape == (4, 2) and av.shape == (4, 2)


def test_mink_domain_splits_zero_leakage():
    tok = MINKTokenizerAdapter()
    data = build_domain_splits(tok)
    assert len(data["train_ids"]) > 50_000
    assert len(data["val_ood_rust"]) > 5_000
    # Verify provenance excludes GPL commit.c
    files = [p["file"] for p in data["provenance"]]
    assert "commit.c" not in files
    assert any("map.rs" in f for f in files)


def test_meta_device_macro_313m_parameter_match():
    with torch.device("meta"):
        gqa_p = parameter_count(GQATransformer(mink_313m_config("math")))
        prx_p = parameter_count(PRAXISModel(praxis_313m_config("math")))
        g41_p = parameter_count(GQATransformer(mink_41m_pilot_config("math")))
        p41_p = parameter_count(PRAXISModel(praxis_41m_pilot_config("math")))
    assert abs(prx_p - gqa_p) / gqa_p < 0.002
    assert abs(p41_p - g41_p) / g41_p < 0.002


def test_amd_smoke_test_fails_closed_on_cpu():
    res = subprocess.run(
        [sys.executable, "-B", str(ROOT / "phase_ix" / "scripts" / "praxis_amd_smoke_test.py"), "--variant", "praxis_v2"],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "BLOCKED:" in res.stderr or "BLOCKED:" in res.stdout
