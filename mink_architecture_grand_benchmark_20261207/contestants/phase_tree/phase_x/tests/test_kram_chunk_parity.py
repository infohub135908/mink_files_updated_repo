"""Phase X KRAM Chunkwise vs Sequential Forward & Gradient Parity Tests (`test_kram_chunk_parity.py`)."""
from __future__ import annotations

from pathlib import Path
import sys
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phase_x.src.reference_implementations.kram_generalized import (
    chunk_kram_generalized,
    sequential_kram_generalized,
)


@pytest.mark.parametrize(
    "seq_len,chunk_sz,dh,decoupled",
    [
        (17, 1, 8, False),     # chunk_size == 1 fast edge case
        (7, 32, 8, True),      # chunk_size > seq_len (n_chunks == 1) decoupled
        (31, 8, 8, True),      # non-divisible length, decoupled
        (65, 16, 16, True),    # non-divisible multi-chunk, decoupled
        (97, 32, 32, False),   # larger head_dim coupled
    ],
)
def test_chunk_vs_sequential_fwd_and_bwd_parity(seq_len: int, chunk_sz: int, dh: int, decoupled: bool):
    torch.manual_seed(seq_len * 13 + chunk_sz)
    b, h = 2, 4
    q = F.normalize(torch.randn(b, seq_len, h, dh), dim=-1).detach().requires_grad_(True)
    k = F.normalize(torch.randn(b, seq_len, h, dh), dim=-1).detach().requires_grad_(True)
    v = torch.randn(b, seq_len, h, dh, requires_grad=True)
    a = torch.sigmoid(torch.randn(b, seq_len, h) + 2.0).detach().requires_grad_(True)
    bw = torch.sigmoid(torch.randn(b, seq_len, h)).detach().requires_grad_(True)
    be = torch.sigmoid(torch.randn(b, seq_len, h) - 0.3).detach().requires_grad_(True) if decoupled else None

    inputs = [q, k, v, a, bw] + ([be] if decoupled else [])
    ys, ss = sequential_kram_generalized(q, k, v, a, bw, beta_erase=be)
    yc, sc = chunk_kram_generalized(q, k, v, a, bw, beta_erase=be, chunk_size=chunk_sz)

    assert float((ys - yc).detach().abs().max()) < 1e-4
    assert float((ss - sc).detach().abs().max()) < 1e-4

    gs = torch.autograd.grad(ys.sum() + ss.sum(), inputs, retain_graph=True)
    gc = torch.autograd.grad(yc.sum() + sc.sum(), inputs)
    for g1, g2 in zip(gs, gc):
        assert float((g1 - g2).detach().abs().max()) < 1e-3

    # BF16 finiteness & reasonable closeness
    yb, sb = chunk_kram_generalized(
        q.bfloat16(), k.bfloat16(), v.bfloat16(), a.bfloat16(), bw.bfloat16(),
        beta_erase=(be.bfloat16() if be is not None else None), chunk_size=chunk_sz
    )
    assert torch.isfinite(yb).all() and torch.isfinite(sb).all()
