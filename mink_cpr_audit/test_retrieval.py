"""Exact-copy tests for code-like strings at increasingly long distances."""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from typing import Dict, List

import torch

from model import CausalTransformer, CPRConfig, MINKCPR, next_token_loss, parameter_count
from train_synthetic import delayed_copy_batch, seed_everything


PAYLOADS: Dict[str, str] = {
    "random_identifier": "vQ7m_alpha_9Zx", "file_path": "/srv/build/src/net/http_parser.py",
    "long_numeric_string": "3141592653589793238462643383279502884197",
    "function_name": "parseHTTPRequestHeadersAndValidate", "code_fragment": "for(i=0;i<n;i++){sum+=a[i];}",
    "repeated_symbols": "<<<<<=====>>>>>::::::;;;;", "key_value": "build_target=linux_x86_64_release",
}


def encode(text: str, vocab: int) -> List[int]:
    return [4 + (byte % (vocab - 4)) for byte in text.encode("utf-8")]


def category_copy_batch(name: str, batch: int, length: int, vocab: int) -> torch.Tensor:
    half = length // 2
    payload = encode(PAYLOADS[name], vocab)
    prefix = (payload * ((half + len(payload) - 1) // len(payload)))[:half]
    x = torch.tensor(prefix + prefix, dtype=torch.long).view(1, -1).repeat(batch, 1)
    # Make each row a cyclic rotation: exact symbols differ, task remains delayed copy.
    return torch.stack([torch.roll(row, shifts=index % half) for index, row in enumerate(x)])


def make_model(kind: str, vocab: int) -> torch.nn.Module:
    return CausalTransformer(vocab_size=vocab, d_model=32, layers=3, nhead=4) if kind == "transformer" else MINKCPR(CPRConfig(vocab_size=vocab, d_model=32, rank=8, levels=4, blocks=3))


def fit(model: torch.nn.Module, steps: int, train_length: int, vocab: int, g: torch.Generator) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    model.train()
    for _ in range(steps):
        x = delayed_copy_batch(16, train_length, vocab, g)
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(x)
        loss = next_token_loss(logits, x)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()


@torch.no_grad()
def score(model: torch.nn.Module, name: str, length: int, vocab: int) -> float:
    x = category_copy_batch(name, 16, length, vocab)
    logits, _ = model(x)
    half = length // 2
    prediction = logits[:, half - 1 : -1].argmax(-1)
    return float((prediction == x[:, half:]).float().mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["cpr", "transformer"], default="cpr")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--train-length", type=int, default=32)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--output", type=Path, default=Path("retrieval_results.csv"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    g = seed_everything(args.seed)
    model = make_model(args.model, 64)
    fit(model, args.steps, args.train_length, 64, g)
    model.eval()
    rows = []
    for length in (16, 32, 64, 128):
        for category in PAYLOADS:
            accuracy = score(model, category, length, 64)
            row = {"model": args.model, "category": category, "distance": length // 2,
                   "sequence_length": length, "steps": args.steps, "parameters": parameter_count(model),
                   "exact_retrieval_accuracy": round(accuracy, 6)}
            rows.append(row)
            print(row)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


if __name__ == "__main__":
    main()
