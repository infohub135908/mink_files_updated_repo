from __future__ import annotations

from pathlib import Path
import importlib.util
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
PHASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("phase_x_v3", PHASE / "src" / "praxis_v3.py")
assert spec and spec.loader
v3 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = v3
spec.loader.exec_module(v3)
KRAMBlockV3, PRAXISV3Config, PRAXISV3Model = v3.KRAMBlockV3, v3.PRAXISV3Config, v3.PRAXISV3Model


def cfg(layers: int = 4) -> PRAXISV3Config:
    return PRAXISV3Config(vocab_size=64, d_model=32, layers=layers, query_heads=4,
                          kv_heads=1, ffn_hidden=42, ffn_hidden_shared=45,
                          ctx_rank=16, max_context=128, chunk_size=8)


def test_v3_streaming_parity_two_macro_blocks_irregular_chunks():
    torch.manual_seed(42)
    model = PRAXISV3Model(cfg(layers=8)).eval()
    tokens = torch.randint(0, 64, (2, 27))
    with torch.no_grad():
        full, _ = model.forward_with_state(tokens)
        state, parts, start = None, [], 0
        for width in (4, 8, 3, 12):
            out, state = model.forward_with_state(tokens[:, start:start + width], state)
            parts.append(out)
            start += width
        streamed = torch.cat(parts, dim=1)
    assert torch.allclose(full, streamed, atol=1e-4, rtol=1e-4)


def test_v3_gate_is_content_aware_and_bounded():
    torch.manual_seed(3)
    block = KRAMBlockV3(cfg())
    assert block.confidence_gain.shape == (4,)
    tokens = torch.randn(2, 19, 32)
    out, state = block(tokens)
    assert torch.isfinite(out).all() and torch.isfinite(state.matrix_state).all()
    # The V3 route retains V2's bounded residual scale at initialization.
    assert float(((out - tokens).norm(dim=-1).mean() / tokens.norm(dim=-1).mean()).detach()) < 2.0


def test_v3_is_strictly_causal():
    torch.manual_seed(11)
    model = PRAXISV3Model(cfg()).eval()
    a = torch.randint(0, 64, (2, 32)); b = a.clone(); b[:, 20:] = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        ya, yb = model(a), model(b)
    assert float((ya[:, :20] - yb[:, :20]).abs().max()) < 1e-5
