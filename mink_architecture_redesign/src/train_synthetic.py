"""Seeded synthetic evaluation for Transformer, delta-memory, and hybrid references."""
from __future__ import annotations

import argparse, csv, json, random, time
from pathlib import Path
from typing import Callable, Dict, Tuple

import torch

from models import lm_loss, make_model, parameters


def seed_all(seed: int) -> torch.Generator:
    random.seed(seed); torch.manual_seed(seed); g = torch.Generator().manual_seed(seed); return g


def local(batch: int, length: int, vocab: int, g: torch.Generator) -> torch.Tensor:
    start = torch.randint(4, vocab, (batch, 1), generator=g); return 4 + (start - 4 + torch.arange(length).view(1, -1)) % (vocab - 4)


def copy(batch: int, length: int, vocab: int, g: torch.Generator) -> torch.Tensor:
    assert length % 2 == 0
    a = torch.randint(4, vocab, (batch, length // 2), generator=g); return torch.cat((a, a), 1)


def associative(batch: int, length: int, vocab: int, g: torch.Generator) -> torch.Tensor:
    """Four records key,value,separator; query key immediately before target."""
    if length < 16: raise ValueError("need at least 16 tokens")
    keys = torch.randint(4, vocab // 2, (batch, 4), generator=g)
    vals = torch.randint(vocab // 2, vocab, (batch, 4), generator=g)
    x = torch.randint(4, vocab, (batch, length), generator=g)
    x[:, :12:3], x[:, 1:12:3], x[:, 2:12:3] = keys, vals, 3
    chosen = torch.randint(0, 4, (batch,), generator=g)
    x[:, -3] = 1; x[:, -2] = keys[torch.arange(batch), chosen]; x[:, -1] = vals[torch.arange(batch), chosen]
    return x


TASKS: Dict[str, Callable[..., torch.Tensor]] = {"local": local, "copy": copy, "associative": associative}


@torch.no_grad()
def evaluate(model: torch.nn.Module, task: str, length: int, batch: int, vocab: int, g: torch.Generator, batches: int) -> Tuple[float, float]:
    model.eval(); losses, accuracies = [], []
    for _ in range(batches):
        x = TASKS[task](batch, length, vocab, g); logits = model(x); losses.append(float(lm_loss(logits, x)))
        if task == "copy": pred, target = logits[:, length // 2 - 1:-1].argmax(-1), x[:, length // 2:]
        elif task == "associative": pred, target = logits[:, -2].argmax(-1), x[:, -1]
        else: pred, target = logits[:, :-1].argmax(-1), x[:, 1:]
        accuracies.append(float((pred == target).float().mean()))
    return sum(losses)/len(losses), sum(accuracies)/len(accuracies)


def run(args: argparse.Namespace) -> dict:
    torch.set_num_threads(args.threads); g = seed_all(args.seed)
    model = make_model(args.model, args.vocab, args.width)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    model.train(); start = time.perf_counter(); last_grad = 0.0
    for _ in range(args.steps):
        x = TASKS[args.task](args.batch, args.length, args.vocab, g); opt.zero_grad(set_to_none=True)
        loss = lm_loss(model(x), x); loss.backward(); last_grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)); opt.step()
    elapsed = time.perf_counter()-start
    val_loss, exact = evaluate(model, args.task, args.length, args.batch, args.vocab, g, args.eval_batches)
    return {"model":args.model,"task":args.task,"seed":args.seed,"length":args.length,"steps":args.steps,"parameters":parameters(model),"seconds":round(elapsed,4),"tokens_per_second":round(args.steps*args.batch*args.length/elapsed,2),"validation_loss":round(val_loss,6),"exact_accuracy":round(exact,6),"gradient_norm":round(last_grad,6),"recurrent_state_elements":model.recurrent_state_elements()}


def main() -> None:
    p=argparse.ArgumentParser(); p.add_argument("--model",choices=["transformer","delta","hybrid"],default="hybrid"); p.add_argument("--task",choices=TASKS,default="copy"); p.add_argument("--length",type=int,default=32); p.add_argument("--steps",type=int,default=300); p.add_argument("--batch",type=int,default=8); p.add_argument("--vocab",type=int,default=64); p.add_argument("--width",type=int,default=64); p.add_argument("--lr",type=float,default=3e-3); p.add_argument("--seed",type=int,default=0); p.add_argument("--threads",type=int,default=1); p.add_argument("--eval-batches",type=int,default=8); p.add_argument("--output",type=Path); args=p.parse_args()
    row=run(args); print(json.dumps(row,indent=2))
    if args.output:
        exists=args.output.exists()
        with args.output.open("a",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(row));
            if not exists:w.writeheader()
            w.writerow(row)


if __name__ == "__main__": main()
