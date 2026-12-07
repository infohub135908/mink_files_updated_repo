"""Reproducible training, evaluation, and SHA-256 verified checkpoint utilities."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Dict, List, Optional

import torch
from torch import Tensor, nn

from src.model.config import PRAXISConfig
from src.model.praxis_model import PRAXISModel, next_token_loss


def set_reproducible_seed(seed: int) -> torch.Generator:
    random.seed(seed)
    torch.manual_seed(seed)
    return torch.Generator().manual_seed(seed)


def cosine_lr(step: int, total_steps: int, max_lr: float, min_lr: float, warmup_steps: int = 0) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    if total_steps <= warmup_steps:
        return max_lr
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def save_checkpoint(
    path: Path,
    model: PRAXISModel,
    optimizer: torch.optim.Optimizer,
    step: int,
    seed: int,
    extra: Optional[dict] = None,
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": vars(model.config) | {"schedule": list(model.config.schedule)},
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "step": step,
        "seed": seed,
        "torch_rng_state": torch.get_rng_state(),
        "extra": extra or {},
    }
    torch.save(payload, path)
    digest = sha256_file(path)
    (path.with_suffix(path.suffix + ".sha256")).write_text(digest + "\n", encoding="utf-8")
    return digest


def load_checkpoint(path: Path, verify_sha256: bool = True) -> dict:
    sha_path = path.with_suffix(path.suffix + ".sha256")
    if verify_sha256 and sha_path.exists():
        expected = sha_path.read_text(encoding="utf-8").strip()
        actual = sha256_file(path)
        if expected != actual:
            raise RuntimeError(f"Checkpoint SHA-256 mismatch: expected {expected}, got {actual}")
    return torch.load(path, map_location="cpu", weights_only=False)


def restore_model_and_optimizer(
    ckpt: dict,
    lr: float = 3e-3,
    weight_decay: float = 0.01,
) -> tuple[PRAXISModel, torch.optim.AdamW, int]:
    cfg_dict = dict(ckpt["config"])
    cfg_dict["schedule"] = tuple(cfg_dict["schedule"])
    cfg = PRAXISConfig(**cfg_dict)
    model = PRAXISModel(cfg)
    model.load_state_dict(ckpt["model_state"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    opt.load_state_dict(ckpt["optimizer_state"])
    if "torch_rng_state" in ckpt:
        torch.set_rng_state(ckpt["torch_rng_state"])
    return model, opt, int(ckpt["step"])


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class TrainHistory:
    losses: List[float]
    grad_norms: List[float]
    elapsed_seconds: float
    tokens_processed: int


def train_lm_steps(
    model: nn.Module,
    batch_fn,
    steps: int,
    lr: float = 3e-3,
    min_lr: float = 3e-4,
    warmup_steps: int = 20,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    use_cosine: bool = False,
    use_chunked_loss: bool = False,
    loss_chunk_size: int = 4096,
    optimizer: Optional[torch.optim.Optimizer] = None,
    start_step: int = 0,
) -> TrainHistory:
    model.train()
    opt = optimizer or torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    losses: List[float] = []
    grad_norms: List[float] = []
    tokens_processed = 0
    t0 = time.perf_counter()

    for s in range(start_step, start_step + steps):
        if use_cosine:
            cur_lr = cosine_lr(s, start_step + steps, lr, min_lr, warmup_steps=warmup_steps)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        tokens = batch_fn(s)
        tokens_processed += int(tokens.numel())
        if use_chunked_loss and hasattr(model, "compute_next_token_loss"):
            loss = model.compute_next_token_loss(tokens, chunk_size=loss_chunk_size)
        else:
            loss = next_token_loss(model(tokens), tokens)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip))
        opt.step()
        losses.append(float(loss.detach()))
        grad_norms.append(gn)

    elapsed = time.perf_counter() - t0
    return TrainHistory(
        losses=losses,
        grad_norms=grad_norms,
        elapsed_seconds=elapsed,
        tokens_processed=tokens_processed,
    )
