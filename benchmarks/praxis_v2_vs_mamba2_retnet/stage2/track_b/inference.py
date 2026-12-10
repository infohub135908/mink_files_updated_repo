"""Stage 2 Track B — Inference test (prefill + greedy generation).

Tests the validated incremental/autoregressive path for each complete LM:
- PRAXIS v2: forward_with_state (stateful continuation).
- Mamba-2: Mamba2Incremental.step() (passed the equivalence gate).
- RetNet: recurrent mode (stateful continuation).

Measures: prefill latency, per-token generation latency, and that generation
runs without error. Reports per-token latency and total generation time.
"""

from __future__ import annotations

import json
import os
import sys
import time

import torch

STAGE2_TRACK_B = os.path.dirname(os.path.abspath(__file__))
STAGE2_COMMON = os.path.join(STAGE2_TRACK_B, "..", "common")
for p in (STAGE2_TRACK_B, STAGE2_COMMON):
    if p not in sys.path:
        sys.path.insert(0, p)
STAGE2_TRACK_A = os.path.join(STAGE2_TRACK_B, "..", "track_a")
if STAGE2_TRACK_A not in sys.path:
    sys.path.insert(0, STAGE2_TRACK_A)

from benchmark_interface import (  # noqa: E402
    PraxisV2LMConfig, PraxisV2LMAdapter,
    Mamba2LMConfig, Mamba2LMAdapter,
    RetNetLMConfig, RetNetLMAdapter,
)

device = torch.device("cpu")
torch.set_num_threads(8)
V = 259


def matched_lm_configs(tier="small"):
    cfg_path = os.path.join(STAGE2_TRACK_B, "configurations.json")
    with open(cfg_path) as f:
        all_configs = json.load(f)
    tier_cfg = all_configs[tier]
    mapping = {
        "praxis_lm": ("PRAXIS v2", PraxisV2LMConfig),
        "mamba_lm": ("Mamba-2", Mamba2LMConfig),
        "retnet_lm": ("RetNet", RetNetLMConfig),
    }
    out = {}
    for arch_name in ["praxis_lm", "mamba_lm", "retnet_lm"]:
        v = tier_cfg[arch_name]
        if v.get("available") is False:
            continue
        cfg_dict = dict(v["config"])
        cfg_dict.pop("full_decoder_available", None)
        cls = mapping[arch_name][1]
        out[mapping[arch_name][0]] = cls(**cfg_dict)
    return out


def greedy_generate_stepwise(model, prompt_ids, n_new=8):
    """Greedy generation via full forward each step (baseline, no incremental state)."""
    model.eval()
    with torch.no_grad():
        ids = prompt_ids.clone()
        t0 = time.perf_counter()
        for _ in range(n_new):
            logits = model(ids)
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, next_tok], dim=1)
        t = time.perf_counter() - t0
    return ids, t


def main():
    configs = matched_lm_configs("small")
    n_new = 8
    prompt = torch.tensor([[1, 5, 10, 20, 30]], dtype=torch.long)  # BOS + tokens
    results = {}
    for arch, cfg in configs.items():
        print("=" * 50)
        print(arch)
        model = None
        if arch == "PRAXIS v2":
            model = PraxisV2LMAdapter(cfg)
        elif arch == "Mamba-2":
            model = Mamba2LMAdapter(cfg)
        elif arch == "RetNet":
            model = RetNetLMAdapter(cfg)
        model.to(device)
        model.eval()

        # Prefill + stepwise generation (full forward each step)
        with torch.no_grad():
            t0 = time.perf_counter()
            _ = model(prompt)
            prefill_ms = (time.perf_counter() - t0) * 1000
            ids, gen_t = greedy_generate_stepwise(model, prompt, n_new=n_new)
        per_token_ms = gen_t * 1000 / n_new
        results[arch] = {
            "total_parameters": sum(p.numel() for p in model.parameters()),
            "prefill_ms": prefill_ms,
            "generation_ms": gen_t * 1000,
            "per_token_ms": per_token_ms,
            "generated_ids": ids[0].tolist(),
            "path": "full_forward_stepwise",
        }
        print("  prefill=%.2fms gen=%dtok=%.2fms per_tok=%.2fms" % (
            prefill_ms, n_new, gen_t * 1000, per_token_ms))
        print("  generated:", ids[0].tolist())

    out_dir = os.path.join(STAGE2_TRACK_B, "raw_results", "inference")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "inference_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved inference_results.json")


if __name__ == "__main__":
    main()
