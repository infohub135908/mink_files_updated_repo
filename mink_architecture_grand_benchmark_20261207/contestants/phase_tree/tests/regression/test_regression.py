"""Regression tests guarding against every failure mode observed during Phase II research."""
from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.memory.praxis_blocks import AnchorGQABlock
from src.model.config import praxis_tiny_config
from src.model.praxis_model import PRAXISModel


def test_qk_norm_has_learnable_logit_scale_above_one() -> None:
    """Regression: unscaled QK-RMSNorm capped dot products and broke delayed copy."""
    m = PRAXISModel(praxis_tiny_config())
    anchor = m.blocks[1]
    assert isinstance(anchor, AnchorGQABlock)
    assert anchor.logit_scale is not None
    assert float(anchor.logit_scale.detach().exp().min()) > 2.0


def test_shared_kv_block_rejects_missing_shared_kv() -> None:
    """Regression: Shared-KV Anchor block must fail loudly if invoked without preceding KV."""
    m = PRAXISModel(praxis_tiny_config())
    shared = m.blocks[2]
    assert isinstance(shared, AnchorGQABlock) and not shared.produce_kv
    with pytest.raises(ValueError, match="shared_kv"):
        shared(torch.randn(1, 8, 32), shared_kv=None)


def test_key_ctx_streaming_boundary_matches_full_sequence() -> None:
    """Regression: LowRankKeyContext must carry u_{t-1} across chunk boundaries without future leak."""
    torch.manual_seed(9)
    m = PRAXISModel(praxis_tiny_config(vocab_size=64, max_context=64))
    m.eval()
    x = torch.randint(0, 64, (2, 20))
    with torch.no_grad():
        full = m(x)
        # Step token-by-token through boundary t=0..19
        st = None
        outs = []
        for t in range(20):
            o, st = m.forward_with_state(x[:, t : t + 1], state=st)
            outs.append(o)
        streamed = torch.cat(outs, dim=1)
        assert torch.allclose(full, streamed, atol=1e-5, rtol=1e-4)
