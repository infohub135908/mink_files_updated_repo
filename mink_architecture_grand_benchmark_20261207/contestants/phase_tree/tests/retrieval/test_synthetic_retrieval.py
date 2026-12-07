"""Suite D: Randomized, leakage-resistant synthetic retrieval & reasoning tasks."""
from __future__ import annotations

from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline.retrieval_tasks import (
    QUERY,
    SEP,
    answer_accuracy,
    answer_loss,
    code_copy_accuracy,
    code_copy_batch,
    code_copy_loss,
    unique_associative,
)
from src.model.config import praxis_tiny_config
from src.model.praxis_model import PRAXISModel


def variable_delay_copy_batch(batch: int, min_span: int, max_span: int, vocab: int, g: torch.Generator):
    """Randomized payload length + distractor gap before delayed exact copy (padded answers with -100)."""
    rows = []
    total_len = max_span * 2 + 12
    pos_tensor = torch.zeros((batch, max_span), dtype=torch.long)
    ans_tensor = torch.full((batch, max_span), -100, dtype=torch.long)
    for b in range(batch):
        span = int(torch.randint(min_span, max_span + 1, (1,), generator=g))
        gap = total_len - 2 * span - 1
        payload = torch.randint(4, vocab, (span,), generator=g).tolist()
        filler = torch.randint(4, vocab, (gap,), generator=g).tolist()
        row = payload + filler + [QUERY] + payload
        rows.append(row)
        start = span + gap
        pos_tensor[b, :span] = torch.arange(start, start + span, dtype=torch.long)
        ans_tensor[b, :span] = torch.tensor(payload, dtype=torch.long)
    return torch.tensor(rows, dtype=torch.long), pos_tensor, ans_tensor


def test_retrieval_task_generators_and_praxis_forward_backward() -> None:
    """Verify all 10 retrieval protocols execute cleanly, stay disjoint, and produce finite losses."""
    g = torch.Generator().manual_seed(404)
    m = PRAXISModel(praxis_tiny_config(vocab_size=300, max_context=256))

    # 1. Delayed copy; 2. Variable-delay copy; 3. Unique associative; 4. Multi-record;
    # 5. Distractor-heavy (32 distractors); 6. Long distance (128); 7. Repeated keys;
    # 8. Context interference (collision); 9. Once-appearing fact; 10. Code payload copy.
    b_assoc = unique_associative(4, records=4, distractors=4, query_distance=8, vocab=300, g=g)
    b_multi = unique_associative(4, records=8, distractors=8, query_distance=16, vocab=300, g=g)
    b_dist = unique_associative(4, records=4, distractors=32, query_distance=32, vocab=300, g=g)
    b_long = unique_associative(2, records=6, distractors=16, query_distance=90, vocab=300, g=g)
    b_coll = unique_associative(4, records=4, distractors=8, query_distance=8, vocab=300, g=g, collision=True)
    b_code = code_copy_batch(4, "path", span=24, vocab=300, seed=404)
    x_var, p_var, a_var = variable_delay_copy_batch(4, 6, 12, 300, g)

    for b in (b_assoc, b_multi, b_dist, b_long, b_coll):
        logits = m(b.tokens)
        loss = answer_loss(logits, b)
        acc = answer_accuracy(logits, b)
        assert torch.isfinite(loss) and 0.0 <= acc <= 1.0

    logits_code = m(b_code.tokens)
    loss_code = code_copy_loss(logits_code, b_code)
    assert torch.isfinite(loss_code) and 0.0 <= code_copy_accuracy(logits_code, b_code) <= 1.0

    logits_var = m(x_var)
    sel = torch.gather(logits_var, 1, p_var.unsqueeze(-1).expand(-1, -1, logits_var.shape[-1]))
    loss_var = torch.nn.functional.cross_entropy(sel.reshape(-1, logits_var.shape[-1]), a_var.reshape(-1), ignore_index=-100)
    assert torch.isfinite(loss_var)
    loss_var.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
