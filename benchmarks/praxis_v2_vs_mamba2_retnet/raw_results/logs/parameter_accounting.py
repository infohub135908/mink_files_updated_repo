"""Objective 5: Parameter accounting report.

Computes ACTUAL parameter counts for each architecture at the Stage 1 test
configuration, by inspecting parameter objects (not inferred from docs).

Key findings recorded:
  - PRAXIS v2 ties input/output embeddings (F.linear(hidden, embedding.weight)),
    so the output head has NO separate parameters; counted once to avoid
    double-counting.
  - Mamba-2 CPU reference is a single mixer block (no embedding, no vocab head).
  - RetNet is the retention core only (no embedding, no vocab head; full decoder
    BLOCKED by fairscale).

Output: raw_results/correctness/parameter_report.json
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, r"D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet")

from adapters.praxis_v2_adapter import PRAXISV2Adapter, PRAXISV2Config  # noqa: E402
from adapters.mamba2_cpu_reference import Mamba2CPUReference  # noqa: E402
from adapters.retnet_adapter import RetNetAdapter  # noqa: E402


def count_model(model):
    total = trainable = non_trainable = 0
    per_param = []
    for name, p in model.named_parameters():
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
        else:
            non_trainable += n
        per_param.append({
            "name": name,
            "numel": n,
            "requires_grad": bool(p.requires_grad),
            "dtype": str(p.dtype),
            "shape": list(p.shape),
        })
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "non_trainable_parameters": non_trainable,
        "named_parameters": per_param,
    }


def main() -> None:
    out_dir = r"D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet\raw_results\correctness"
    os.makedirs(out_dir, exist_ok=True)

    report = {"generated_at_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(), "architectures": {}}

    # ---- PRAXIS v2 (complete model, tied embeddings) ----
    cfg = PRAXISV2Config(
        vocab_size=16, d_model=8, layers=4, query_heads=2, kv_heads=1,
        ffn_hidden=16, ffn_hidden_shared=16, ctx_rank=4, chunk_size=4,
        max_context=64, backend="math",
        schedule=("anchor_kv", "anchor_shared", "kram", "kram"),
    )
    pm = PRAXISV2Adapter(cfg)
    pc = pm.parameter_count()
    report["architectures"]["praxis_v2"] = {
        "testing_level": "complete_model",
        "config": pm.config_to_dict(),
        "parameter_accounting": pc,
        "embedding_tied": True,
        "tie_mechanism": "F.linear(hidden, embedding.weight) in forward; output head has no separate parameters (counted once)",
    }

    # ---- Mamba-2 CPU reference (architecture core: mixer block) ----
    mm = Mamba2CPUReference(d_model=16, d_state=8, d_conv=4, expand=2, headdim=8, ngroups=1, chunk_size=4)
    mcfg = {
        "d_model": 16, "d_state": 8, "d_conv": 4, "expand": 2,
        "headdim": 8, "ngroups": 1, "chunk_size": 4,
        "d_inner": 2 * 16, "nheads": (2 * 16) // 8,
    }
    report["architectures"]["mamba2"] = {
        "testing_level": "architecture_core",
        "config": mcfg,
        "parameter_accounting": mm.parameter_count(),
        "embedding_tied": None,
        "note": "Mixer block only; no input embedding or vocab output head.",
    }

    # ---- RetNet retention core (architecture core) ----
    rm = RetNetAdapter(embed_dim=16, value_dim=16, num_heads=4, recurrent_chunk_size=4)
    rcfg = {"embed_dim": 16, "value_dim": 16, "num_heads": 4,
            "head_dim": 16 // 4, "key_dim": 16 // 4, "recurrent_chunk_size": 4}
    report["architectures"]["retnet"] = {
        "testing_level": "architecture_core",
        "config": rcfg,
        "parameter_accounting": rm.parameter_count(),
        "embedding_tied": None,
        "note": "Retention core only; no input embedding or vocab output head. Full decoder BLOCKED (fairscale).",
    }

    path = os.path.join(out_dir, "parameter_report.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Wrote", path)
    for name, info in report["architectures"].items():
        pa = info["parameter_accounting"]
        print("  %-10s level=%-16s total=%-6d trainable=%-6d non_trainable=%-6d" % (
            name, info["testing_level"], pa["total_parameters"],
            pa["trainable_parameters"], pa["non_trainable_parameters"]))


if __name__ == "__main__":
    main()
