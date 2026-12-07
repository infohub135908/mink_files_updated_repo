"""Suite F: Multi-seed numerical stability, activation bounds, gradient flow, and BF16 CPU check."""
from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model.config import PRAXISConfig, praxis_tiny_config
from src.model.praxis_model import PRAXISModel, next_token_loss


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_multi_seed_stability_8_layers(seed: int) -> None:
    torch.manual_seed(seed)
    c = PRAXISConfig(
        vocab_size=64,
        d_model=48,
        layers=8,
        query_heads=4,
        kv_heads=2,
        ffn_hidden=64,
        ffn_hidden_shared=64,
        ctx_rank=16,
        chunk_size=16,
        max_context=128,
        backend="math",
    )
    m = PRAXISModel(c)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=0.01)
    g = torch.Generator().manual_seed(1000 + seed)
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        x = torch.randint(0, 64, (4, 64), generator=g)
        logits = m(x)
        assert torch.isfinite(logits).all()
        assert logits.abs().max().item() < 100.0
        loss = next_token_loss(logits, x)
        assert torch.isfinite(loss)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
        assert 1e-5 < gn < 1e4
        opt.step()


def test_bfloat16_cpu_forward_backward_stability() -> None:
    torch.manual_seed(55)
    c = praxis_tiny_config(vocab_size=64, max_context=64)
    m = PRAXISModel(c).to(torch.bfloat16)
    x = torch.randint(0, 64, (2, 48))
    logits = m(x)
    assert logits.dtype == torch.bfloat16
    assert torch.isfinite(logits).all()
    loss = next_token_loss(logits.float(), x)
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"non-finite bf16 grad in {name}"
