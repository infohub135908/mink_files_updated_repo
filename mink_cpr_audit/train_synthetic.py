"""Reproducible small CPU training runs for MINK-CPR and a Transformer baseline."""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch import Tensor, nn

from model import CPRConfig, CausalTransformer, MINKCPR, next_token_loss, parameter_count


SPECIAL = {"pad": 0, "query": 1, "answer": 2, "sep": 3}


def seed_everything(seed: int) -> torch.Generator:
    random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return generator


def local_batch(batch: int, length: int, vocab: int, g: torch.Generator) -> Tensor:
    """A local deterministic cycle; tests short-range next-token prediction."""
    starts = torch.randint(4, vocab, (batch, 1), generator=g)
    increments = torch.arange(length).view(1, -1)
    return 4 + (starts - 4 + increments) % (vocab - 4)


def periodic_batch(batch: int, length: int, vocab: int, g: torch.Generator) -> Tensor:
    """A per-example four-token periodic pattern."""
    pattern = torch.randint(4, vocab, (batch, 4), generator=g)
    return pattern.repeat(1, (length + 3) // 4)[:, :length]


def delayed_copy_batch(batch: int, length: int, vocab: int, g: torch.Generator) -> Tensor:
    """Random identifiers followed by an exact delayed copy (length must be even)."""
    half = length // 2
    values = torch.randint(4, vocab, (batch, half), generator=g)
    return torch.cat((values, values), dim=1)


def associative_batch(batch: int, length: int, vocab: int, g: torch.Generator) -> Tensor:
    """Four key/value records; final token is the value for the queried key.

    Keys and values use distinct numeric ranges to stop a frequency shortcut.
    """
    if length < 16:
        raise ValueError("associative task needs length >= 16")
    keys = torch.randint(4, max(5, vocab // 2), (batch, 4), generator=g)
    values = torch.randint(max(5, vocab // 2), vocab, (batch, 4), generator=g)
    x = torch.randint(4, vocab, (batch, length), generator=g)
    x[:, :12:3], x[:, 1:12:3], x[:, 2:12:3] = keys, values, SPECIAL["sep"]
    choice = torch.randint(0, 4, (batch,), generator=g)
    x[:, -3] = SPECIAL["query"]
    x[:, -2] = keys[torch.arange(batch), choice]
    x[:, -1] = values[torch.arange(batch), choice]
    return x


TASKS = {
    "local": local_batch,
    "periodic": periodic_batch,
    "copy": delayed_copy_batch,
    "associative": associative_batch,
}


def make_model(kind: str, vocab: int, levels: int, variant: str) -> nn.Module:
    if kind == "transformer":
        # Positional table plus three layers is close to the CPR reference's count.
        return CausalTransformer(vocab_size=vocab, d_model=32, layers=3, nhead=4)
    # Three blocks (40,576 parameters) is within 13% of the baseline's 36,000.
    config = CPRConfig(vocab_size=vocab, d_model=32, rank=8, levels=levels, blocks=3)
    return MINKCPR(config)


def kwargs_for_variant(variant: str) -> Dict[str, object]:
    choices: Dict[str, Dict[str, object]] = {
        "full": {},
        "no_detail": {"detail_mode": "none"},
        "no_coarse_update": {"use_coarse_update": False},
        "no_synthesis": {"use_synthesis": False},
        "random_detail": {"detail_mode": "random"},
    }
    return choices[variant]


@torch.no_grad()
def evaluate(model: nn.Module, task: str, batches: int, batch_size: int, length: int, vocab: int, g: torch.Generator, variant: str) -> Tuple[float, float]:
    model.eval()
    losses, exact = [], []
    for _ in range(batches):
        x = TASKS[task](batch_size, length, vocab, g)
        logits, _ = model(x, **kwargs_for_variant(variant))
        losses.append(float(next_token_loss(logits, x)))
        if task == "associative":
            prediction = logits[:, -2, :].argmax(-1)
            exact.append(float((prediction == x[:, -1]).float().mean()))
        elif task == "copy":
            # Prediction at t=half-1 is the first copied identifier token.
            half = length // 2
            prediction = logits[:, half - 1 : -1, :].argmax(-1)
            exact.append(float((prediction == x[:, half:]).float().mean()))
        else:
            prediction = logits[:, :-1, :].argmax(-1)
            exact.append(float((prediction == x[:, 1:]).float().mean()))
    return sum(losses) / len(losses), sum(exact) / len(exact)


def train(args: argparse.Namespace) -> Dict[str, object]:
    torch.set_num_threads(args.threads)
    g = seed_everything(args.seed)
    model = make_model(args.model, args.vocab, args.levels, args.variant)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    start = time.perf_counter()
    latest_stats: Dict[str, float] = {}
    model.train()
    for step in range(1, args.steps + 1):
        x = TASKS[args.task](args.batch_size, args.length, args.vocab, g)
        optimizer.zero_grad(set_to_none=True)
        logits, stats = model(x, collect_stats=(step == args.steps), **kwargs_for_variant(args.variant))
        loss = next_token_loss(logits, x)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == args.steps and stats:
            for name, values in stats.items():
                latest_stats[name] = float(torch.stack(values).mean()) if values else 0.0
            latest_stats["gradient_norm"] = float(grad_norm)
    elapsed = time.perf_counter() - start
    val_loss, retrieval = evaluate(model, args.task, args.eval_batches, args.batch_size, args.length, args.vocab, g, args.variant)
    row: Dict[str, object] = {
        "model": args.model, "variant": args.variant, "task": args.task, "seed": args.seed,
        "length": args.length, "levels": args.levels, "steps": args.steps,
        "parameters": parameter_count(model), "train_seconds": round(elapsed, 4),
        "tokens_per_second": round(args.steps * args.batch_size * args.length / elapsed, 2),
        "validation_loss": round(val_loss, 6), "exact_retrieval_accuracy": round(retrieval, 6),
        **{key: round(value, 6) for key, value in latest_stats.items()},
    }
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["cpr", "transformer"], default="cpr")
    parser.add_argument("--variant", choices=["full", "no_detail", "no_coarse_update", "no_synthesis", "random_detail"], default="full")
    parser.add_argument("--task", choices=TASKS, default="copy")
    parser.add_argument("--length", type=int, default=32)
    parser.add_argument("--levels", type=int, default=3)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--vocab", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    row = train(args)
    print(json.dumps(row, indent=2, sort_keys=True))
    if args.output:
        exists = args.output.exists()
        with args.output.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if not exists:
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
