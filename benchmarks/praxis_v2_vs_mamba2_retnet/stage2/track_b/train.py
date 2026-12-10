"""Stage 2 Track B — Complete language model training.

Trains complete decoder language models (embedding + architecture stack +
tied output head) on the deterministic synthetic corpus with next-token
cross-entropy loss. Same data, tokenizer, steps, and token budget for all
contestants. Corrects the Stage 1 testing-level mismatch (complete LM vs
complete LM).

Results saved to raw_results/training/.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

STAGE2_TRACK_B = os.path.dirname(os.path.abspath(__file__))
STAGE2_COMMON = os.path.join(STAGE2_TRACK_B, "..", "common")
for p in (STAGE2_TRACK_B, STAGE2_COMMON):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmark_interface import (  # noqa: E402
    PraxisV2LMConfig, PraxisV2LMAdapter,
    Mamba2LMConfig, Mamba2LMAdapter,
    RetNetLMConfig, RetNetLMAdapter,
)


def matched_lm_configs(tier: str = "small"):
    """Load the matched complete-LM configs from parameter matching."""
    cfg_path = os.path.join(STAGE2_TRACK_B, "configurations.json")
    with open(cfg_path) as f:
        all_configs = json.load(f)
    tier_cfg = all_configs[tier]
    out = {}
    mapping = {
        "praxis_lm": ("PRAXIS v2", PraxisV2LMConfig),
        "mamba_lm": ("Mamba-2", Mamba2LMConfig),
        "retnet_lm": ("RetNet", RetNetLMAdapter.__name__ and RetNetLMConfig),
    }
    for arch_name in ["praxis_lm", "mamba_lm", "retnet_lm"]:
        v = tier_cfg[arch_name]
        if v.get("available") is False:
            continue
        cfg_dict = dict(v["config"])
        cfg_dict.pop("full_decoder_available", None)  # not a constructor arg
        if arch_name == "praxis_lm":
            out["PRAXIS v2"] = PraxisV2LMConfig(**cfg_dict)
        elif arch_name == "mamba_lm":
            out["Mamba-2"] = Mamba2LMConfig(**cfg_dict)
        elif arch_name == "retnet_lm":
            out["RetNet"] = RetNetLMConfig(**cfg_dict)
    return out


def next_token_loss(logits: Tensor, targets: Tensor) -> Tensor:
    """Next-token CE: predict targets[i] from logits[i]."""
    return F.cross_entropy(logits.view(-1, logits.shape[-1]), targets.view(-1))


def perplexity(loss: float) -> float:
    return math.exp(min(loss, 20.0))


def train_architecture(architecture: str, tier: str = "small", seed: int = 0,
                       steps: int = 600, batch_size: int = 8, lr: float = 1e-3,
                       out_dir: Optional[str] = None) -> dict:
    import numpy as np  # local import
    torch.manual_seed(seed)
    device = torch.device("cpu")
    torch.set_num_threads(8)

    configs = matched_lm_configs(tier)
    cfg = configs[architecture]
    model = None
    if architecture == "PRAXIS v2":
        model = PraxisV2LMAdapter(cfg)
    elif architecture == "Mamba-2":
        model = Mamba2LMAdapter(cfg)
    elif architecture == "RetNet":
        model = RetNetLMAdapter(cfg)
    else:
        raise ValueError(architecture)
    model.to(device)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    # Load corpus
    data_dir = os.path.join(STAGE2_TRACK_B, "raw_results", "datasets")
    train_ids = torch.load(os.path.join(data_dir, "train_ids.pt"))
    train_lab = torch.load(os.path.join(data_dir, "train_labels.pt"))
    val_ids = torch.load(os.path.join(data_dir, "val_ids.pt"))
    val_lab = torch.load(os.path.join(data_dir, "val_labels.pt"))
    test_ids = torch.load(os.path.join(data_dir, "test_ids.pt"))
    test_lab = torch.load(os.path.join(data_dir, "test_labels.pt"))

    n_train = train_ids.shape[0]
    results = {"architecture": architecture, "tier": tier, "seed": seed,
               "steps": steps, "batch_size": batch_size, "lr": lr,
               "vocab_size": cfg.vocab_size,
               "train_loss_curve": [], "eval": {}}

    t0 = time.perf_counter()
    for step in range(steps):
        # random batch from train
        idx = torch.randint(0, n_train, (batch_size,))
        x = train_ids[idx].to(device)
        y = train_lab[idx].to(device)
        opt.zero_grad()
        logits = model(x)
        loss = next_token_loss(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        results["train_loss_curve"].append({
            "step": step, "loss": float(loss.item()),
        })
        if step % 100 == 0 or step == steps - 1:
            print("  step %d/%s loss=%.4f" % (step + 1, steps, loss.item()))

    train_seconds = time.perf_counter() - t0
    results["train_seconds"] = train_seconds

    # Evaluate on val and test
    model.eval()
    with torch.no_grad():
        for split_name, ids, lab in (("val", val_ids, val_lab), ("test", test_ids, test_lab)):
            total_loss = 0.0
            total_tok = 0
            correct = 0
            total = 0
            bs = batch_size
            for i in range(0, ids.shape[0], bs):
                xb = ids[i:i + bs].to(device)
                yb = lab[i:i + bs].to(device)
                logits = model(xb)
                loss = next_token_loss(logits, yb)
                # non-pad tokens
                pad = 0
                valid = yb != -100
                if valid.any():
                    pred = logits.argmax(dim=-1)
                    correct += int(((pred == yb) & valid).sum().item())
                    total += int(valid.sum().item())
                    total_loss += float(loss.item()) * int(valid.sum().item())
                    total_tok += int(valid.sum().item())
            avg_loss = total_loss / max(total_tok, 1)
            ppl = perplexity(avg_loss)
            acc = correct / max(total, 1)
            results["eval"][split_name] = {
                "loss": avg_loss,
                "perplexity": ppl,
                "next_token_accuracy": acc,
                "tokens": total_tok,
            }
            print("  %s: loss=%.4f ppl=%.2f acc=%.4f" % (
                split_name, avg_loss, ppl, acc))

    results["parameter_report"] = {
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        safe_name = architecture.replace(" ", "_")
        with open(os.path.join(out_dir, "%s_seed%d.json" % (safe_name, seed)), "w") as f:
            json.dump(results, f, indent=2)

    return model, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--architecture", required=True,
                    choices=["PRAXIS v2", "Mamba-2", "RetNet"])
    ap.add_argument("--tier", default="small")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    from typing import Optional
    out_dir = args.out_dir or os.path.join(
        STAGE2_TRACK_B, "raw_results", "training")
    model, results = train_architecture(
        args.architecture, tier=args.tier, seed=args.seed, steps=args.steps,
        batch_size=args.batch_size, lr=args.lr, out_dir=out_dir)
    print("\n%s seed %s: total_params=%d train_s=%.1f" % (
        args.architecture, args.seed,
        results["parameter_report"]["total_parameters"],
        results["train_seconds"]))
    for split, r in results["eval"].items():
        print("  %s: loss=%.4f ppl=%.2f acc=%.4f" % (
            split, r["loss"], r["perplexity"], r["next_token_accuracy"]))


if __name__ == "__main__":
    main()
