"""Phase X MultiTapKeyContext & SoftBoundedRMSNorm Unit Tests (`test_context_projection.py`)."""
from __future__ import annotations

from pathlib import Path
import sys
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.operations.kram_ops import LowRankKeyContext
from phase_x.src.candidate_blocks.ops_v3 import MultiTapKeyContext, SoftBoundedRMSNorm


@pytest.mark.parametrize("taps", [1, 2])
def test_multitap_key_ctx_causality_and_streaming(taps: int):
    torch.manual_seed(11 + taps)
    ctx = MultiTapKeyContext(32, 32, 16, rank=16, taps=taps)
    u = torch.randn(2, 24, 32, requires_grad=True)

    # Full forward vs perturbed future at t >= 15
    u_pert = u.detach().clone()
    u_pert[:, 15:, :] = torch.randn(2, 9, 32)
    dq1, dk1, _ = ctx(u)
    dq2, dk2, _ = ctx(u_pert)
    # Wait: u_{t-1} affects t=16, never t<=15! Verify positions <=15 unaffected!
    assert float((dq1[:, :16] - dq2[:, :16]).detach().abs().max()) < 1e-6
    assert float((dk1[:, :16] - dk2[:, :16]).detach().abs().max()) < 1e-6

    # Irregular chunk streaming vs full sequence
    for splits in ([12, 12], [1] * 24, [7, 0, 5, 12]):
        st = None
        dqs, dks = [], []
        pos = 0
        for s in splits:
            dq_c, dk_c, st = ctx(u[:, pos : pos + s], prev_u=st)
            dqs.append(dq_c); dks.append(dk_c)
            pos += s
        assert float((dq1 - torch.cat(dqs, dim=1)).detach().abs().max()) < 1e-5
        assert float((dk1 - torch.cat(dks, dim=1)).detach().abs().max()) < 1e-5

    # Gradient flow across both taps
    loss = (dq1.sum() + dk1.sum())
    loss.backward()
    assert torch.isfinite(u.grad).all()
    for p in ctx.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_tap1_matches_lowrankkeycontext_parameters():
    a = LowRankKeyContext(64, 64, 16, rank=24)
    b = MultiTapKeyContext(64, 64, 16, rank=24, taps=1)
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters())


def test_soft_bounded_rmsnorm_preserves_small_and_caps_large():
    norm = SoftBoundedRMSNorm(16)
    tiny = torch.randn(4, 8, 16) * 1e-3
    out_tiny = norm(tiny)
    # No noise inflation: tiny energy stays ~identical
    assert float((out_tiny - tiny).abs().max()) < 1e-6

    huge = torch.randn(4, 8, 16) * 100.0
    out_huge = norm(huge)
    rms_huge = out_huge.square().mean(-1).sqrt()
    assert float(rms_huge.max()) <= 1.0 + 1e-5
