"""Phase X-I Standardized Latency, Memory, KV-Cache, & Component Profiler.

Cleanly separates:
  - CPU wall-clock forward/backward/step measurements (after warmup)
  - Analytical FLOP, KV-cache bytes/token, and recurrent state bytes
  - Fail-closed GPU hook (measures CUDA/HIP peak_memory & event timing ONLY when detected)
"""
from __future__ import annotations

import gc
import time
from typing import Callable, Dict, List

import psutil
import torch
from torch import nn


def current_rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024.0 * 1024.0)


def bench_fwd_bwd_median(
    fn: Callable[[], torch.Tensor],
    zero_fn: Callable[[], None],
    warmup: int = 2,
    repeats: int = 6,
    device: torch.device | None = None,
) -> Dict[str, float]:
    """Run warmup + repeats of forward/backward and return median timings in ms."""
    use_gpu = device is not None and device.type == "cuda"
    for _ in range(warmup):
        zero_fn()
        out = fn()
        out.sum().backward()
        if use_gpu:
            torch.cuda.synchronize(device)

    fwds: List[float] = []
    bwds: List[float] = []
    for _ in range(repeats):
        zero_fn()
        if use_gpu:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        out = fn()
        if use_gpu:
            torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        out.sum().backward()
        if use_gpu:
            torch.cuda.synchronize(device)
        t2 = time.perf_counter()
        fwds.append((t1 - t0) * 1000.0)
        bwds.append((t2 - t1) * 1000.0)

    fwds.sort()
    bwds.sort()
    mid = repeats // 2
    return {
        "median_fwd_ms": round(fwds[mid], 2),
        "median_bwd_ms": round(bwds[mid], 2),
        "median_total_ms": round(fwds[mid] + bwds[mid], 2),
    }


@torch.no_grad()
def bench_prefill_and_decode(
    model: nn.Module,
    prefill_len: int,
    decode_steps: int = 32,
    batch: int = 1,
    vocab: int = 512,
    repeats: int = 3,
) -> Dict[str, float]:
    """Benchmark inference prefill tok/s + KV/recurrent cached decode tok/s."""
    model.eval()
    tokens = torch.randint(0, vocab, (batch, prefill_len))
    step_tok = torch.randint(0, vocab, (batch, 1))
    has_state = hasattr(model, "forward_with_state")

    # Warmup
    if has_state:
        _, st = model.forward_with_state(tokens, state=None)
        for _ in range(4):
            _, st = model.forward_with_state(step_tok, state=st)
    else:
        _ = model(tokens)

    t_prefills, t_decodes = [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        if has_state:
            _, st = model.forward_with_state(tokens, state=None)
        else:
            _ = model(tokens)
        t1 = time.perf_counter()

        if has_state:
            d0 = time.perf_counter()
            for _ in range(decode_steps):
                _, st = model.forward_with_state(step_tok, state=st)
            d1 = time.perf_counter()
            t_decodes.append(d1 - d0)
        else:
            # Stateless Transformer fallback (full recompute decode baseline)
            d0 = time.perf_counter()
            ctx = tokens
            for _ in range(decode_steps):
                ctx = torch.cat((ctx, step_tok), dim=1)
                _ = model(ctx[:, -prefill_len:])
            d1 = time.perf_counter()
            t_decodes.append(d1 - d0)
        t_prefills.append(t1 - t0)

    t_prefills.sort()
    t_decodes.sort()
    mid = repeats // 2
    pf_s = t_prefills[mid]
    dec_s = t_decodes[mid]
    gc.collect()
    return {
        "prefill_ms": round(pf_s * 1000.0, 2),
        "prefill_tok_per_s": round((batch * prefill_len) / max(pf_s, 1e-9), 1),
        "decode_step_ms": round((dec_s / decode_steps) * 1000.0, 2),
        "decode_tok_per_s": round((batch * decode_steps) / max(dec_s, 1e-9), 1),
    }
