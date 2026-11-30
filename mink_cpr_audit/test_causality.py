"""Executable causality, shape, finite-value, and gradient tests."""
from __future__ import annotations

import argparse
import itertools

import torch

from model import CPRConfig, MINKCPR, completed_indices, next_token_loss


def check_clock() -> None:
    for length in (1, 2, 3, 7, 8, 9, 16, 17, 32, 33, 64, 128):
        for level in range(1, 5):
            index, available = completed_indices(length, 2**level, torch.device("cpu"))
            for t in range(length):
                expected = (t + 1) // (2**level) - 1
                assert bool(available[t]) == (expected >= 0)
                assert int(index[t]) == max(0, expected)


def check_model(length: int, levels: int) -> None:
    torch.manual_seed(1000 + length * 10 + levels)
    model = MINKCPR(CPRConfig(vocab_size=64, d_model=32, rank=8, levels=levels, blocks=2))
    model.eval()
    tokens = torch.randint(0, 64, (2, length))
    logits, stats = model(tokens, collect_stats=True)
    assert logits.shape == (2, length, 64), logits.shape
    assert torch.isfinite(logits).all()
    assert len(stats["detail_norm"]) == min(levels, length.bit_length() - 1) * 2

    # Every prefix output must be unaffected by changing all strictly later inputs.
    with torch.no_grad():
        original, _ = model(tokens)
        for boundary in range(length):
            changed = tokens.clone()
            if boundary + 1 < length:
                changed[:, boundary + 1 :] = (changed[:, boundary + 1 :] + 17) % 64
            perturbed, _ = model(changed)
            if not torch.equal(original[:, : boundary + 1], perturbed[:, : boundary + 1]):
                difference = (original[:, : boundary + 1] - perturbed[:, : boundary + 1]).abs().max().item()
                raise AssertionError(f"future leakage at length={length}, levels={levels}, t={boundary}, max_diff={difference}")

    model.train()
    logits, _ = model(tokens)
    loss = next_token_loss(logits, tokens)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    check_clock()
    lengths = (16, 32) if args.quick else (16, 32, 64, 128)
    levels = (2, 3) if args.quick else (2, 3, 4)
    for length, level in itertools.product(lengths, levels):
        check_model(length, level)
        print(f"PASS length={length} levels={level}")
    print("PASS completion clock, shapes, finite outputs, gradients, and exhaustive future perturbations")


if __name__ == "__main__":
    main()
