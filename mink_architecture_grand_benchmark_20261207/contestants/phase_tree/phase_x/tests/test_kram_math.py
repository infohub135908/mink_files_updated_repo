"""Phase X KRAM Mathematical & Boundary Integrity Tests (`test_kram_math.py`)."""
from __future__ import annotations

from pathlib import Path
import sys
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phase_x.src.reference_implementations.kram_generalized import (
    chunk_kram_generalized,
    sequential_kram_generalized,
)


def test_kram_orthogonal_exact_write_read_and_overwrite():
    dh = 8
    eye = torch.eye(dh)
    k0 = eye[0].view(1, 1, 1, dh)
    k1 = eye[1].view(1, 1, 1, dh)
    v0 = torch.randn(1, 1, 1, dh)
    v1 = torch.randn(1, 1, 1, dh)
    v0_new = torch.randn(1, 1, 1, dh)

    k = torch.cat([k0, k1, k0, k0], dim=1)
    q = torch.cat([k0, k1, k0, k1], dim=1)
    v = torch.cat([v0, v1, v0_new, torch.zeros_like(v0)], dim=1)
    alpha = torch.ones(1, 4, 1)
    bw = torch.tensor([[[1.0], [1.0], [1.0], [0.0]]])
    be = bw.clone()

    y, state = chunk_kram_generalized(q, k, v, alpha, bw, beta_erase=be, chunk_size=2)
    assert torch.allclose(y[:, 0], v0[:, 0], atol=1e-5)
    assert torch.allclose(y[:, 2], v0_new[:, 0], atol=1e-5)
    assert torch.allclose(y[:, 3], v1[:, 0], atol=1e-5)
    assert torch.isfinite(state).all()


def test_kram_decoupled_erase_write_behavior():
    # Pure soft erase (beta_erase=0.5, beta_write=0.0) halves stored energy without erasing orthogonal keys
    dh = 8
    eye = torch.eye(dh)
    k0 = eye[0].view(1, 1, 1, dh)
    v0 = torch.ones(1, 1, 1, dh) * 2.0
    q = torch.cat([k0, k0], dim=1)
    k = torch.cat([k0, k0], dim=1)
    v = torch.cat([v0, torch.ones_like(v0) * 99.0], dim=1)
    alpha = torch.ones(1, 2, 1)
    bw = torch.tensor([[[1.0], [0.0]]])
    be = torch.tensor([[[1.0], [0.5]]])

    y, _ = chunk_kram_generalized(q, k, v, alpha, bw, beta_erase=be, chunk_size=2)
    assert torch.allclose(y[:, 1], v0[:, 0] * 0.5, atol=1e-5)


def test_kram_collinear_and_extreme_decay_stability():
    torch.manual_seed(99)
    b, t, h, dh = 2, 128, 4, 16
    base_k = F.normalize(torch.randn(b, 1, h, dh), dim=-1).expand(b, t, h, dh).contiguous()
    q = F.normalize(torch.randn(b, t, h, dh), dim=-1)
    v = torch.randn(b, t, h, dh) * 5.0
    # Mix tiny and near-1.0 decays
    a = torch.sigmoid(torch.cat([torch.full((b, t // 2, h), -6.0), torch.full((b, t // 2, h), 6.0)], dim=1))
    bw = torch.full((b, t, h), 0.7)
    be = torch.full((b, t, h), 0.85)

    ys, ss = sequential_kram_generalized(q, base_k, v, a, bw, beta_erase=be)
    yc, sc = chunk_kram_generalized(q, base_k, v, a, bw, beta_erase=be, chunk_size=16)
    assert torch.isfinite(yc).all() and torch.isfinite(sc).all()
    assert float((ys - yc).abs().max()) < 1e-4
    assert float((ss - sc).abs().max()) < 1e-4


def test_kram_empty_and_extreme_initial_state():
    q0 = torch.zeros(2, 0, 4, 8)
    s_init = torch.randn(2, 4, 8, 8) * 1e-3
    y0, s0 = chunk_kram_generalized(q0, q0, q0, torch.zeros(2, 0, 4), torch.zeros(2, 0, 4), initial_state=s_init)
    assert y0.shape == (2, 0, 4, 8)
    assert torch.equal(s0, s_init)
