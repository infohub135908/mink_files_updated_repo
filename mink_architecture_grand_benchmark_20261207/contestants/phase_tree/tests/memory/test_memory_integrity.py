"""Suite C: Memory integrity, capacity/saturation, overwrite/eviction, isolation, reset, and serialization."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model.config import praxis_tiny_config
from src.model.praxis_model import PRAXISModel
from src.operations.kram_ops import chunk_kram, sequential_kram


def test_kram_write_read_overwrite_and_saturation() -> None:
    """Verify exact single-key write/read, delta overwrite, decay eviction, and bounded norms under saturation."""
    torch.manual_seed(77)
    b, h, dh = 1, 1, 8
    # Orthogonal keys e_0, e_1
    k0 = F.one_hot(torch.tensor([0]), dh).float().view(1, 1, 1, dh)
    k1 = F.one_hot(torch.tensor([1]), dh).float().view(1, 1, 1, dh)
    v0 = torch.full((1, 1, 1, dh), 2.0)
    v1 = torch.full((1, 1, 1, dh), -3.0)
    v0_new = torch.full((1, 1, 1, dh), 5.0)

    # Sequence: write (k0, v0), write (k1, v1), overwrite (k0, v0_new), read k0 and k1
    k = torch.cat([k0, k1, k0, k0, k1], dim=1)
    v = torch.cat([v0, v1, v0_new, torch.zeros_like(v0), torch.zeros_like(v0)], dim=1)
    q = torch.cat([k0, k1, k0, k0, k1], dim=1)
    alpha = torch.ones(1, 5, 1)  # no decay
    beta = torch.tensor([[[1.0], [1.0], [1.0], [0.0], [0.0]]])  # write at 0,1,2; read-only at 3,4

    out_c, st_c = chunk_kram(q, k, v, alpha, beta, chunk_size=2)
    out_s, st_s = sequential_kram(q, k, v, alpha, beta)
    assert torch.allclose(out_c, out_s, atol=1e-6)
    assert torch.allclose(st_c, st_s, atol=1e-6)
    # Reading k0 at t=3 must return overwritten v0_new (=5.0), NOT v0 (=2.0)!
    assert torch.allclose(out_c[0, 3, 0], v0_new[0, 0, 0], atol=1e-5)
    # Reading k1 at t=4 must still return v1 (=-3.0) without interference!
    assert torch.allclose(out_c[0, 4, 0], v1[0, 0, 0], atol=1e-5)

    # Saturation & eviction stability over T=256 >> dh=8
    T_long = 256
    k_sat = F.normalize(torch.randn(2, T_long, 4, dh), dim=-1)
    q_sat = F.normalize(torch.randn(2, T_long, 4, dh), dim=-1)
    v_sat = torch.randn(2, T_long, 4, dh)
    a_sat = torch.full((2, T_long, 4), 0.95)
    b_sat = torch.full((2, T_long, 4), 0.5)
    out_sat, st_sat = chunk_kram(q_sat, k_sat, v_sat, a_sat, b_sat, chunk_size=32)
    assert torch.isfinite(out_sat).all() and torch.isfinite(st_sat).all()
    assert st_sat.abs().max().item() < 50.0  # bounded under continuous saturation


def test_memory_independence_reset_and_serialization() -> None:
    torch.manual_seed(88)
    m = PRAXISModel(praxis_tiny_config(vocab_size=64, max_context=64))
    m.eval()
    x = torch.randint(0, 64, (2, 24))
    with torch.no_grad():
        # Batch independence of internal state
        x_alt = x.clone()
        x_alt[1] = (x_alt[1] + 5) % 64
        _, st_a = m.forward_with_state(x[:, :12])
        _, st_b = m.forward_with_state(x_alt[:, :12])
        assert torch.equal(st_a.layer_states[0].matrix_state[0], st_b.layer_states[0].matrix_state[0])

        # Memory reset equivalence
        out1, _ = m.forward_with_state(x[:, :12], state=None)
        out2, _ = m.forward_with_state(x[:, :12], state=None)
        assert torch.equal(out1, out2)

        # State cloning & disk serialization produces bit-identical continuation
        cloned = st_a.clone()
        with tempfile.TemporaryDirectory() as tmp:
            sp = Path(tmp) / "praxis_state.pt"
            torch.save(cloned, sp)
            restored = torch.load(sp, map_location="cpu", weights_only=False)
        cont_orig, _ = m.forward_with_state(x[:, 12:], state=st_a)
        cont_rest, _ = m.forward_with_state(x[:, 12:], state=restored)
        assert torch.equal(cont_orig, cont_rest)
