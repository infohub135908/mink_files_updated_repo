"""Fail-closed AMD ROCm / MI300X smoke test for MINK-PRAXIS (Phase VIII & Phase IX-V2).

Refuses to run on CPU or non-HIP devices (exits with explicit BLOCKED error).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model.config import praxis_41m_pilot_config
from src.model.praxis_model import PRAXISModel, next_token_loss, parameter_count
from phase_ix.src.praxis_v2 import PRAXISV2Config, PRAXISV2Model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["praxis_v1", "praxis_v2"], default="praxis_v2")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sequence-length", type=int, default=128)
    args = parser.parse_args()

    if not torch.cuda.is_available() or not getattr(torch.version, "hip", None):
        raise RuntimeError(
            "BLOCKED: requires a real AMD ROCm/HIP device (torch.cuda.is_available() and torch.version.hip); "
            "no CPU or CUDA substitute is permitted."
        )
    try:
        import flash_attn  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("BLOCKED: required AMD FlashAttention backend is unavailable") from exc

    device = torch.device("cuda")
    if args.variant == "praxis_v1":
        cfg = praxis_41m_pilot_config("flash_attn")
        model = PRAXISModel(cfg).to(device=device, dtype=torch.bfloat16)
    else:
        c1 = praxis_41m_pilot_config("flash_attn")
        cfg = PRAXISV2Config(
            vocab_size=c1.vocab_size,
            d_model=c1.d_model,
            layers=c1.layers,
            query_heads=c1.query_heads,
            kv_heads=c1.kv_heads,
            ffn_hidden=c1.ffn_hidden,
            ffn_hidden_shared=c1.ffn_hidden_shared,
            ctx_rank=c1.ctx_rank,
            chunk_size=c1.chunk_size,
            max_context=c1.max_context,
            backend="flash_attn",
            schedule=("anchor_kv", "anchor_shared", "kram", "kram"),
        )
        model = PRAXISV2Model(cfg).to(device=device, dtype=torch.bfloat16)

    if args.sequence_length > cfg.max_context:
        raise ValueError("sequence_length exceeds max_context")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    tokens = torch.randint(0, cfg.vocab_size, (args.batch_size, args.sequence_length), device=device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    loss = next_token_loss(model(tokens).float(), tokens)
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    if not torch.isfinite(loss):
        raise RuntimeError("FAILED: non-finite loss on ROCm device")
    print(json.dumps({
        "status": "PASS",
        "variant": args.variant,
        "parameters": parameter_count(model),
        "loss": float(loss),
        "seconds": elapsed,
        "tokens_per_second": args.batch_size * args.sequence_length / elapsed,
        "peak_memory_bytes": torch.cuda.max_memory_allocated(device),
        "device": torch.cuda.get_device_name(0),
        "hip": torch.version.hip,
    }, indent=2))


if __name__ == "__main__":
    main()
