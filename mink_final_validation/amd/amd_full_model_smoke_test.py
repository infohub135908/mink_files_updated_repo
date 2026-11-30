"""Run one real GQA pilot-model training step on a HIP/ROCm host, or fail closed."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gqa_model import GQATransformer, mink_41m_pilot_config, next_token_loss, parameter_count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sequence-length", type=int, default=128)
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.version.hip:
        raise RuntimeError("BLOCKED: requires a real AMD ROCm device; no CPU or CUDA substitute is permitted")
    try:
        import flash_attn  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("BLOCKED: required GQA FlashAttention backend is unavailable") from exc
    cfg = mink_41m_pilot_config("flash_attn")
    if args.sequence_length > cfg.max_context:
        raise ValueError("sequence length exceeds pilot context")
    device = torch.device("cuda")
    model = GQATransformer(cfg).to(device=device, dtype=torch.bfloat16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    tokens = torch.randint(0, cfg.vocab_size, (args.batch_size, args.sequence_length), device=device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    loss = next_token_loss(model(tokens).float(), tokens)
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    if not torch.isfinite(loss):
        raise RuntimeError("FAILED: non-finite pilot-model loss")
    print(json.dumps({"status": "PASS", "architecture": "GQA control", "parameters": parameter_count(model), "loss": float(loss), "seconds": elapsed, "tokens_per_second": args.batch_size * args.sequence_length / elapsed, "peak_memory_bytes": torch.cuda.max_memory_allocated(device), "device": torch.cuda.get_device_name(0), "hip": torch.version.hip}, indent=2))


if __name__ == "__main__":
    main()
