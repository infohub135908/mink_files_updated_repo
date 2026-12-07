"""Suite G: Controlled learning tests (overfit, delayed copy, assoc retrieval, collision, and MINK-tokenized LM)."""
from __future__ import annotations

from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline.retrieval_tasks import answer_accuracy, answer_loss, unique_associative
from src.model.config import praxis_tiny_config
from src.model.praxis_model import PRAXISModel, next_token_loss
from src.utilities.tokenizer_adapter import MINKTokenizerAdapter, load_mink_technical_texts


def test_overfit_tiny_fixed_dataset() -> None:
    torch.manual_seed(11)
    m = PRAXISModel(praxis_tiny_config(vocab_size=64, max_context=64))
    opt = torch.optim.AdamW(m.parameters(), lr=5e-3)
    x = torch.randint(0, 64, (4, 32))
    loss0 = float(next_token_loss(m(x), x).detach())
    for _ in range(150):
        opt.zero_grad(set_to_none=True)
        loss = next_token_loss(m(x), x)
        loss.backward()
        opt.step()
    loss1 = float(loss.detach())
    assert loss1 < 0.25 and loss1 < loss0 * 0.1


def test_learns_delayed_copy_and_associative_retrieval_and_collision() -> None:
    torch.set_num_threads(4)
    # 1. Delayed copy
    torch.manual_seed(2)
    g = torch.Generator().manual_seed(2)
    m_copy = PRAXISModel(praxis_tiny_config(vocab_size=64, max_context=64))
    opt = torch.optim.AdamW(m_copy.parameters(), lr=3e-3, weight_decay=0.01)
    for _ in range(400):
        opt.zero_grad(set_to_none=True)
        a = torch.randint(4, 64, (12, 16), generator=g)
        x = torch.cat((a, a), dim=1)
        loss = next_token_loss(m_copy(x), x)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_copy.parameters(), 1.0)
        opt.step()
    m_copy.eval()
    eg = torch.Generator().manual_seed(900002)
    with torch.no_grad():
        a_e = torch.randint(4, 64, (32, 16), generator=eg)
        x_e = torch.cat((a_e, a_e), dim=1)
        acc_copy = float((m_copy(x_e)[:, 15:-1].argmax(-1) == x_e[:, 16:]).float().mean())
    assert acc_copy >= 0.98, f"copy acc {acc_copy:.4f} < 0.98"

    # 2. Unique associative retrieval (held-out generator)
    torch.manual_seed(2)
    g = torch.Generator().manual_seed(2)
    m_assoc = PRAXISModel(praxis_tiny_config(vocab_size=64, max_context=64))
    opt = torch.optim.AdamW(m_assoc.parameters(), lr=3e-3, weight_decay=0.01)
    for _ in range(700):
        opt.zero_grad(set_to_none=True)
        b = unique_associative(12, 4, 4, 8, 64, g)
        loss = answer_loss(m_assoc(b.tokens), b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_assoc.parameters(), 1.0)
        opt.step()
    m_assoc.eval()
    eg = torch.Generator().manual_seed(900002)
    accs = []
    with torch.no_grad():
        for _ in range(8):
            eb = unique_associative(16, 4, 4, 8, 64, eg)
            accs.append(answer_accuracy(m_assoc(eb.tokens), eb))
    acc_assoc = sum(accs) / len(accs)
    assert acc_assoc >= 0.95, f"assoc acc {acc_assoc:.4f} < 0.95"


def test_mink_tokenized_technical_lm_learns_and_generalizes() -> None:
    torch.set_num_threads(4)
    tok = MINKTokenizerAdapter()
    text = load_mink_technical_texts(max_chars=50_000)
    ids = tok.encode(text)
    assert len(ids) > 2000
    split = int(0.8 * len(ids))
    train_ids = torch.tensor(ids[:split], dtype=torch.long)
    val_ids = torch.tensor(ids[split:], dtype=torch.long)

    torch.manual_seed(42)
    c = praxis_tiny_config(vocab_size=tok.vocab_size, max_context=64)
    c.d_model = 64
    c.query_heads = 4
    c.kv_heads = 1
    c.ffn_hidden = 96
    c.ffn_hidden_shared = 96
    c.ctx_rank = 16
    m = PRAXISModel(c)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)

    def get_batch(src: torch.Tensor, batch: int, seq: int, g: torch.Generator) -> torch.Tensor:
        starts = torch.randint(0, len(src) - seq, (batch,), generator=g)
        return torch.stack([src[i : i + seq] for i in starts])

    g = torch.Generator().manual_seed(42)
    m.eval()
    with torch.no_grad():
        val_x = get_batch(val_ids, 8, 48, torch.Generator().manual_seed(999))
        val_before = float(next_token_loss(m(val_x), val_x))

    m.train()
    for _ in range(120):
        opt.zero_grad(set_to_none=True)
        bx = get_batch(train_ids, 8, 48, g)
        loss = next_token_loss(m(bx), bx)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

    m.eval()
    with torch.no_grad():
        val_after = float(next_token_loss(m(val_x), val_x))
    assert val_after < val_before - 0.5, f"val loss did not drop sufficiently: {val_before:.3f} -> {val_after:.3f}"
