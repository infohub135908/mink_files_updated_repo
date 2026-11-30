"""Deterministic integrity tests for the associative-retrieval data protocol."""
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from retrieval_tasks import ANSWER, QUERY, SEP, answer_loss, unique_associative


def assert_batch_integrity(batch):
    records = batch.metadata["records"]
    key_lo, key_hi = batch.metadata["key_namespace"]
    value_lo, value_hi = batch.metadata["value_namespace"]
    query_start = records * 3 + batch.metadata["distractors"] + batch.metadata["query_distance"]
    assert key_hi <= value_lo, "namespaces overlap"
    for row, answer, position in zip(batch.tokens, batch.answers, batch.answer_positions):
        mapping = {}
        keys = []
        for index in range(records):
            key, value, separator = row[3 * index:3 * index + 3].tolist()
            assert key_lo <= key < key_hi and value_lo <= value < value_hi and separator == SEP
            keys.append(key)
            mapping[key] = value  # explicit last-write-wins rule
        if not batch.metadata["collision"]:
            assert len(keys) == len(set(keys))
        assert row[query_start].item() == QUERY
        query_key = row[query_start + 1].item()
        target_in_sequence = row[query_start + 2].item()
        assert mapping[query_key] == target_in_sequence == answer.item()
        assert position.item() == query_start + 1


def main():
    g1 = torch.Generator().manual_seed(17)
    g2 = torch.Generator().manual_seed(17)
    a = unique_associative(32, 4, 5, 7, 64, g1)
    b = unique_associative(32, 4, 5, 7, 64, g2)
    assert torch.equal(a.tokens, b.tokens) and torch.equal(a.answers, b.answers)
    assert_batch_integrity(a)
    assert_batch_integrity(unique_associative(32, 4, 2, 3, 64, g1, collision=True))
    logits = torch.randn(32, a.tokens.shape[1], 64, requires_grad=True)
    answer_loss(logits, a).backward()
    nonzero_positions = logits.grad.abs().sum(-1).ne(0)
    expected = torch.zeros_like(nonzero_positions)
    expected[torch.arange(32), a.answer_positions] = True
    assert torch.equal(nonzero_positions, expected), "loss includes non-answer positions"
    try:
        unique_associative(1, 8, 0, 0, 20, g1)
    except ValueError:
        pass
    else:
        raise AssertionError("impossible disjoint namespaces must fail")
    print("PASS retrieval namespaces, deterministic generation, label mapping, collision rule, and answer-only loss")


if __name__ == "__main__":
    main()
