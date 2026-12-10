"""Stage 2 Track A — Training loop.

Trains each architecture's task model (embedding + matched core + readout head)
on the deterministic task suite. Same data, seeds, steps, and token budget for
all contestants. Results saved to raw_results.

Usage:
  python train.py [--architecture PRAXIS|Mamba-2|RetNet] [--tier small] [--seed N]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

STAGE2_TRACK_A = os.path.dirname(os.path.abspath(__file__))
STAGE2_COMMON = os.path.join(STAGE2_TRACK_A, "..", "common")
for p in (STAGE2_TRACK_A, STAGE2_COMMON):
    if p not in sys.path:
        sys.path.insert(0, p)

from data_generation import make_specs, build_task  # noqa: E402
from task_model import TaskLM  # noqa: E402
from benchmark_interface import (  # noqa: E402
    PraxisV2CoreConfig, Mamba2CoreConfig, RetNetCoreConfig,
)


def matched_core_configs(tier: str = "small"):
    """Return the matched small-tier core configs (from parameter matching).

    Loaded from stage2/track_a/configurations.json so the training uses the
    ACTUALLY MATCHED budgets (not hardcoded guesses).
    """
    cfg_path = os.path.join(STAGE2_TRACK_A, "configurations.json")
    with open(cfg_path) as f:
        all_configs = json.load(f)
    tier_cfg = all_configs[tier]
    out = {}
    for arch_name in ["praxis_core", "mamba_core", "retnet_core"]:
        v = tier_cfg[arch_name]
        if v.get("available") is False:
            continue
        cfg_dict = v["config"]
        if arch_name == "praxis_core":
            out["PRAXIS v2"] = PraxisV2CoreConfig(**cfg_dict)
        elif arch_name == "mamba_core":
            out["Mamba-2"] = Mamba2CoreConfig(**cfg_dict)
        elif arch_name == "retnet_core":
            out["RetNet"] = RetNetCoreConfig(**cfg_dict)
    return out


def masked_cross_entropy(logits: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """Mean CE over masked positions. target has -100 where no target."""
    if not mask.any():
        return logits.sum() * 0.0
    logits_f = logits[mask]          # [M, V]
    target_f = target[mask]          # [M]
    return F.cross_entropy(logits_f, target_f)


def accuracy(logits: Tensor, target: Tensor, mask: Tensor):
    """Return (exact_match_frac, token_acc) over masked positions."""
    if not mask.any():
        return 0.0, 0.0
    pred = logits.argmax(dim=-1)     # [B, T]
    correct = (pred == target) & mask
    token_acc = correct[mask].float().mean().item()
    # exact match: all masked positions correct in a sequence
    seq_correct = []
    for b in range(target.shape[0]):
        m = mask[b]
        if m.any():
            seq_correct.append(bool(correct[b][m].all().item()))
    exact = sum(seq_correct) / len(seq_correct) if seq_correct else 0.0
    return exact, token_acc


def train_architecture(architecture: str, tier: str = "small", seed: int = 0,
                       steps: int = 400, batch_size: int = 4, lr: float = 1e-3,
                       task_vocab_size: int = 64, seq_len: int = 32,
                       out_dir: Optional[str] = None) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cpu")
    torch.set_num_threads(8)

    configs = matched_core_configs(tier)
    core_cfg = configs[architecture]
    model = TaskLM(architecture, core_cfg, task_vocab_size=task_vocab_size, seed=seed)
    model.to(device)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    specs = make_specs(seed=1000 + seed, seq_len=seq_len, n_train=2000,
                       n_val=512, n_test=1024, vocab_size=task_vocab_size)
    tasks = {name: build_task(name, specs[name]) for name in specs}
    task_names = list(tasks.keys())

    # Train on a mixture of tasks
    results = {"architecture": architecture, "tier": tier, "seed": seed,
               "steps": steps, "batch_size": batch_size, "lr": lr,
               "seq_len": seq_len, "task_vocab_size": task_vocab_size,
               "train_loss_curve": [], "eval": {}}

    t0 = time.perf_counter()
    for step in range(steps):
        # sample a task
        tname = task_names[step % len(task_names)]
        task = tasks[tname]
        x, y, m = task.generate(batch_size)
        x = x.to(device); y = y.to(device); m = m.to(device)

        opt.zero_grad()
        logits = model(x)
        loss = masked_cross_entropy(logits, y, m)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        results["train_loss_curve"].append({
            "step": step, "task": tname, "loss": float(loss.item()),
        })
        if step % 50 == 0 or step == steps - 1:
            print("  step %d/%s task=%s loss=%.4f" % (
                step + 1, steps, tname, loss.item()))

    train_seconds = time.perf_counter() - t0
    results["train_seconds"] = train_seconds

    # Evaluate on test for each task
    model.eval()
    with torch.no_grad():
        for tname in task_names:
            task = tasks[tname]
            batches = task.generate_split(512, batch_size=batch_size)
            exacts = []; toks = []; losses = []
            for x, y, m in batches:
                x = x.to(device); y = y.to(device); m = m.to(device)
                logits = model(x)
                loss = masked_cross_entropy(logits, y, m)
                ex, tk = accuracy(logits, y, m)
                losses.append(float(loss.item()) * m.sum().item())
                exacts.append(ex); toks.append(tk)
            # weight by mask count
            total_mask = sum(int(b[2].sum().item()) for b in batches)
            avg_loss = sum(losses) / max(total_mask, 1)
            results["eval"][tname] = {
                "exact_match": float(sum(ex for ex in exacts) / len(exacts)),
                "token_accuracy": float(sum(tk for tk in toks) / len(toks)),
                "loss": avg_loss,
            }
            print("  eval %s: exact=%.4f token=%.4f loss=%.4f" % (
                tname, results["eval"][tname]["exact_match"],
                results["eval"][tname]["token_accuracy"],
                results["eval"][tname]["loss"]))

    results["parameter_report"] = model.parameter_report()
    results["core_parameter_count"] = model.core_params
    results["interface_parameter_count"] = model.interface_params

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "%s_seed%d.json" % (architecture, seed)), "w") as f:
            json.dump(results, f, indent=2)

    return model, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--architecture", required=True,
                    choices=["PRAXIS v2", "Mamba-2", "RetNet"])
    ap.add_argument("--tier", default="small")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(
        STAGE2_TRACK_A, "raw_results", "training")
    model, results = train_architecture(
        args.architecture, tier=args.tier, seed=args.seed, steps=args.steps,
        batch_size=args.batch_size, lr=args.lr, out_dir=out_dir)
    print("\n%s seed %s: core_params=%d interface_params=%d" % (
        args.architecture, args.seed,
        results["core_parameter_count"], results["interface_parameter_count"]))
    print("Eval summary:")
    for tname, r in results["eval"].items():
        print("  %-20s exact=%.4f token=%.4f" % (
            tname, r["exact_match"], r["token_accuracy"]))


if __name__ == "__main__":
    from typing import Optional
    main()
