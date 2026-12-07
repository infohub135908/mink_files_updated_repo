"""Suite A & E: Basic correctness, backend parity, chunked loss, checkpoints, batch independence, and tokenizer contract."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model.config import PRAXISConfig, praxis_313m_config, praxis_41m_pilot_config, praxis_tiny_config
from src.model.praxis_model import (
    PRAXISModel,
    expected_parameter_count,
    next_token_loss,
    parameter_count,
)
from src.training.trainer import load_checkpoint, restore_model_and_optimizer, save_checkpoint
from src.utilities.tokenizer_adapter import MINKTokenizerAdapter


def test_parameter_counts_and_config_validation() -> None:
    c_tiny = praxis_tiny_config()
    m_tiny = PRAXISModel(c_tiny)
    assert parameter_count(m_tiny) == expected_parameter_count(c_tiny) == 37752
    assert expected_parameter_count(praxis_41m_pilot_config("math")) == 41_083_906
    assert expected_parameter_count(praxis_313m_config("math")) == 313_248_660
    assert list(n for n, _ in m_tiny.named_parameters()).count("embedding.weight") == 1

    with pytest.raises(ValueError):
        PRAXISConfig(layers=5).validate()
    with pytest.raises(ValueError):
        PRAXISConfig(d_model=30, query_heads=4).validate()


def test_forward_backward_and_optimizer_step() -> None:
    torch.manual_seed(7)
    c = praxis_tiny_config(vocab_size=64, max_context=64)
    m = PRAXISModel(c)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x = torch.randint(0, 64, (2, 33))
    logits = m(x)
    assert logits.shape == (2, 33, 64)
    assert torch.isfinite(logits).all()

    loss = next_token_loss(logits, x)
    assert torch.isfinite(loss)
    w_before = m.embedding.weight.detach().clone()
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None, f"missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad for {name}"
    opt.step()
    assert not torch.equal(w_before, m.embedding.weight)


def test_chunk_vs_sequential_kram_equivalence() -> None:
    torch.manual_seed(11)
    c_chunk = praxis_tiny_config(vocab_size=64, max_context=64)
    c_seq = praxis_tiny_config(vocab_size=64, max_context=64)
    c_seq.use_sequential_ref = True
    m1 = PRAXISModel(c_chunk)
    m2 = PRAXISModel(c_seq)
    m2.load_state_dict(m1.state_dict())

    x = torch.randint(0, 64, (2, 37))
    y1 = m1(x)
    y2 = m2(x)
    assert torch.allclose(y1, y2, atol=1e-5, rtol=1e-4)
    next_token_loss(y1, x).backward()
    next_token_loss(y2, x).backward()
    for (n, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-3), f"grad mismatch on {n}"


def test_sdpa_vs_math_parity_and_flash_fail_closed() -> None:
    torch.manual_seed(13)
    c_math = praxis_tiny_config(vocab_size=64, max_context=64)
    c_sdpa = praxis_tiny_config(vocab_size=64, max_context=64)
    c_sdpa.backend = "sdpa"
    m1 = PRAXISModel(c_math)
    m2 = PRAXISModel(c_sdpa)
    m2.load_state_dict(m1.state_dict())
    x = torch.randint(0, 64, (2, 29))
    assert torch.allclose(m1(x), m2(x), atol=1e-5, rtol=1e-4)

    c_fa = praxis_tiny_config(vocab_size=64, max_context=64)
    c_fa.backend = "flash_attn"
    m_fa = PRAXISModel(c_fa)
    with pytest.raises(RuntimeError, match="flash_attn"):
        m_fa(x)


def test_chunked_loss_matches_standard() -> None:
    torch.manual_seed(19)
    c = praxis_tiny_config(vocab_size=128, max_context=64)
    m1 = PRAXISModel(c)
    m2 = PRAXISModel(c)
    m2.load_state_dict(m1.state_dict())
    x = torch.randint(0, 128, (2, 25))
    l1 = next_token_loss(m1(x), x)
    l2 = m2.compute_next_token_loss(x, chunk_size=32)
    assert torch.allclose(l1, l2, atol=1e-5, rtol=1e-5)
    l1.backward()
    l2.backward()
    for (n, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-4), n


def test_defensive_token_validation() -> None:
    m = PRAXISModel(praxis_tiny_config(vocab_size=32, max_context=16))
    for bad in (
        torch.zeros(2, 4, dtype=torch.float32),
        torch.zeros(2, 4, 1, dtype=torch.long),
        torch.full((2, 4), -1, dtype=torch.long),
        torch.full((2, 4), 32, dtype=torch.long),
        torch.zeros(2, 17, dtype=torch.long),
    ):
        with pytest.raises((TypeError, ValueError)):
            m(bad)


def test_batch_independence_across_sizes_and_lengths() -> None:
    torch.manual_seed(23)
    m = PRAXISModel(praxis_tiny_config(vocab_size=64, max_context=64))
    m.eval()
    row0 = torch.randint(0, 64, (1, 21))
    row1 = torch.randint(0, 64, (1, 21))
    row1_alt = (row1 + 7) % 64
    with torch.no_grad():
        out_single = m(row0)
        out_pair_a = m(torch.cat((row0, row1), dim=0))[0:1]
        out_pair_b = m(torch.cat((row0, row1_alt), dim=0))[0:1]
        assert torch.allclose(out_single, out_pair_a, atol=1e-6, rtol=1e-5)
        assert torch.allclose(out_single, out_pair_b, atol=1e-6, rtol=1e-5)
        # Mixed sequence lengths executed independently
        out_short = m(row0[:, :11])
        assert torch.allclose(out_short, out_single[:, :11], atol=1e-6, rtol=1e-5)


def test_checkpoint_save_sha256_and_restore_parity() -> None:
    torch.manual_seed(31)
    c = praxis_tiny_config(vocab_size=64, max_context=64)
    m = PRAXISModel(c)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x = torch.randint(0, 64, (2, 20))
    next_token_loss(m(x), x).backward()
    opt.step()

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "praxis_step1.pt"
        save_checkpoint(ckpt_path, m, opt, step=1, seed=31)
        loaded = load_checkpoint(ckpt_path, verify_sha256=True)
        m2, opt2, step2 = restore_model_and_optimizer(loaded, lr=1e-3)
        assert step2 == 1
        m.eval(); m2.eval()
        with torch.no_grad():
            assert torch.equal(m(x), m2(x))
        # Corruption must fail SHA check
        ckpt_path.write_bytes(ckpt_path.read_bytes() + b"corrupt")
        with pytest.raises(RuntimeError, match="SHA-256"):
            load_checkpoint(ckpt_path, verify_sha256=True)


def test_mink_tokenizer_adapter_readonly() -> None:
    tok = MINKTokenizerAdapter()
    assert tok.vocab_size == 512
    sample = "int main(void) { return 0x7f; }"
    ids = tok.encode(sample, add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_id and ids[-1] == tok.eos_id
    assert all(0 <= i < tok.vocab_size for i in ids)
    assert tok.decode(ids) == sample
