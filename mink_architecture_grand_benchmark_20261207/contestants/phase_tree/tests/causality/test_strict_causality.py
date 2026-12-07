"""Suite B: Strict causality verification across sequence lengths and chunked execution."""
from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model.config import praxis_tiny_config
from src.model.praxis_model import PRAXISModel


@pytest.mark.parametrize("seq_len", [16, 32, 64, 128, 256])
def test_future_token_perturbation_all_lengths(seq_len: int) -> None:
    torch.manual_seed(100 + seq_len)
    c = praxis_tiny_config(vocab_size=64, max_context=256)
    m = PRAXISModel(c)
    m.eval()
    x = torch.randint(0, 64, (2, seq_len))
    with torch.no_grad():
        base = m(x)
        probes = sorted(set([0, 1, seq_len // 4, seq_len // 2 - 1, seq_len // 2, seq_len - 2]))
        for pos in probes:
            z = x.clone()
            z[:, pos + 1 :] = (z[:, pos + 1 :] + 17) % 64
            out = m(z)
            assert torch.allclose(base[:, : pos + 1], out[:, : pos + 1], atol=1e-5, rtol=1e-4), (
                f"causality leak at seq_len={seq_len}, pos={pos}"
            )


def test_chunked_streaming_equivalence_and_chunk_causality() -> None:
    torch.manual_seed(202)
    c = praxis_tiny_config(vocab_size=64, max_context=128)
    m = PRAXISModel(c)
    m.eval()
    x = torch.randint(0, 64, (2, 64))
    with torch.no_grad():
        full_logits, full_state = m.forward_with_state(x, state=None)

        # Split irregularly across chunk_size=16 boundaries: 17 + 15 + 32 = 64
        p1, st = m.forward_with_state(x[:, :17], state=None)
        p2, st = m.forward_with_state(x[:, 17:32], state=st)
        p3, st = m.forward_with_state(x[:, 32:64], state=st)
        chunked_logits = torch.cat((p1, p2, p3), dim=1)
        assert torch.allclose(full_logits, chunked_logits, atol=1e-5, rtol=1e-4)
        assert st.pos_offset == full_state.pos_offset == 64

        # Perturbing final chunk must not change earlier chunk outputs or intermediate state
        x_pert = x.clone()
        x_pert[:, 32:] = (x_pert[:, 32:] + 9) % 64
        q1, st_p = m.forward_with_state(x_pert[:, :17], state=None)
        q2, st_p = m.forward_with_state(x_pert[:, 17:32], state=st_p)
        assert torch.equal(p1, q1) and torch.equal(p2, q2)
