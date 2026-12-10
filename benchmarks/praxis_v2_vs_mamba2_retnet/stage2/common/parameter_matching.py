"""Stage 2 parameter matching.

Searches each architecture's configuration space to find parameter-matched
configurations across PRAXIS v2, Mamba-2, and RetNet.

Matching rules (stage2_protocol.md Requirement 1):
  - Match based on ACTUAL instantiated parameters (count_parameters), not
    theoretical estimates.
  - Track A: match architecture-core budgets (excludes embedding/output head).
  - Track B: match total language-model budgets (includes embedding + head).
  - Target within 1%; permit up to 3% when structurally impossible.
  - Count tied weights once.
  - Three tiers (small / medium / large) where feasible.
  - Do not add meaningless parameters or remove functional components.

Outputs:
  stage2/track_a/configurations.json   (matched core configs per tier)
  stage2/track_a/parameter_report.json
  stage2/track_b/configurations.json   (matched total-model configs per tier)
  stage2/track_b/parameter_report.json

Memory note: candidate builders instantiate each model, count its parameters,
then discard the model. Only (name, config, param_count) tuples are retained,
keeping memory low.
"""

from __future__ import annotations

import json
import os
import sys

STAGE2_COMMON = os.path.dirname(os.path.abspath(__file__))
if STAGE2_COMMON not in sys.path:
    sys.path.insert(0, STAGE2_COMMON)

STAGE1_ADAPTERS = r"D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet\adapters"
if STAGE1_ADAPTERS not in sys.path:
    sys.path.insert(0, STAGE1_ADAPTERS)

from benchmark_interface import (  # noqa: E402
    PraxisV2CoreConfig, PraxisV2CoreAdapter,
    PraxisV2LMConfig, PraxisV2LMAdapter,
    Mamba2CoreConfig, Mamba2CoreAdapter,
    Mamba2LMConfig, Mamba2LMAdapter,
    RetNetCoreConfig, RetNetCoreAdapter,
    RetNetLMConfig, RetNetLMAdapter,
)

import torch

PREFERRED_TOL = 0.01   # 1%
MAX_TOL = 0.03         # 3%

ARCH_NAMES_CORE = ["praxis_core", "mamba_core", "retnet_core"]
ARCH_NAMES_LM = ["praxis_lm", "mamba_lm", "retnet_lm"]

# ---------------------------------------------------------------------------
# Candidate builders: instantiate, count params, discard model
# ---------------------------------------------------------------------------

def _count(adapter_fn):
    a = None
    try:
        a = adapter_fn()
        return a.parameter_report()["total_parameters"]
    except Exception:
        return None
    finally:
        del a
        try:
            import gc
            gc.collect()
        except Exception:
            pass


def praxis_core_candidates():
    out = []
    for d_model in [16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 72, 80]:
        for layers in [4, 8, 12, 16]:
            if layers % 4 != 0:
                continue
            for qh in [2, 4, 8]:
                if d_model % qh != 0:
                    continue
                dh = d_model // qh
                if dh % 2 != 0:
                    continue
                for ffn_mult in [1.5, 2.0, 2.5, 3.0]:
                    ffn = int(d_model * ffn_mult)
                    cfg = PraxisV2CoreConfig(
                        d_model=d_model, layers=layers, query_heads=qh, kv_heads=1,
                        ffn_hidden=ffn, ffn_hidden_shared=ffn,
                        ctx_rank=max(4, d_model // 2), chunk_size=4,
                    )
                    p = _count(lambda c=cfg: PraxisV2CoreAdapter(c))
                    if p is not None:
                        out.append(("praxis_core", cfg, p))
    return out


def mamba_core_candidates():
    out = []
    for d_model in [16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 72, 80, 88, 96]:
        if (2 * d_model) % 8 != 0:
            continue
        for d_state in [8, 16, 32, 64]:
            cfg = Mamba2CoreConfig(
                d_model=d_model, d_state=d_state, d_conv=4, expand=2, headdim=8,
                ngroups=1, chunk_size=4,
            )
            p = _count(lambda c=cfg: Mamba2CoreAdapter(c))
            if p is not None:
                out.append(("mamba_core", cfg, p))
    return out


def retnet_core_candidates():
    out = []
    for embed_dim in [16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 72, 80, 88, 96]:
        for nh in [2, 4, 8]:
            if embed_dim % nh != 0:
                continue
            cfg = RetNetCoreConfig(
                embed_dim=embed_dim, value_dim=embed_dim, num_heads=nh,
                recurrent_chunk_size=4,
            )
            p = _count(lambda c=cfg: RetNetCoreAdapter(c))
            if p is not None:
                out.append(("retnet_core", cfg, p))
    return out


def praxis_lm_candidates():
    out = []
    for d_model in [16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 72, 80]:
        for layers in [4, 8, 12, 16]:
            if layers % 4 != 0:
                continue
            for qh in [2, 4, 8]:
                if d_model % qh != 0:
                    continue
                dh = d_model // qh
                if dh % 2 != 0:
                    continue
                for ffn_mult in [1.5, 2.0, 2.5, 3.0]:
                    ffn = int(d_model * ffn_mult)
                    cfg = PraxisV2LMConfig(
                        vocab_size=259, d_model=d_model, layers=layers,
                        query_heads=qh, kv_heads=1, ffn_hidden=ffn,
                        ffn_hidden_shared=ffn, ctx_rank=max(4, d_model // 2),
                        chunk_size=4,
                    )
                    p = _count(lambda c=cfg: PraxisV2LMAdapter(c))
                    if p is not None:
                        out.append(("praxis_lm", cfg, p))
    return out


def mamba_lm_candidates():
    out = []
    for d_model in [16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 72, 80, 88, 96]:
        if (2 * d_model) % 8 != 0:
            continue
        for d_state in [8, 16, 32, 64]:
            cfg = Mamba2LMConfig(
                vocab_size=259, d_model=d_model, d_state=d_state, d_conv=4,
                expand=2, headdim=8, ngroups=1, chunk_size=4, tie_embeddings=True,
            )
            p = _count(lambda c=cfg: Mamba2LMAdapter(c))
            if p is not None:
                out.append(("mamba_lm", cfg, p))
    return out


def retnet_lm_candidates():
    out = []
    for embed_dim in [16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 72, 80, 88, 96]:
        for nh in [2, 4, 8]:
            if embed_dim % nh != 0:
                continue
            cfg = RetNetLMConfig(
                vocab_size=259, embed_dim=embed_dim, value_dim=embed_dim,
                num_heads=nh, ffn_dim=int(embed_dim * 4), layers=4,
                recurrent_chunk_size=4, tie_embeddings=True,
            )
            p = _count(lambda c=cfg: RetNetLMAdapter(c))
            if p is not None:
                out.append(("retnet_lm", cfg, p))
    return out


def find_closest(candidates, target):
    """Return (name, cfg, params, abs_diff) closest to target.

    Returns (None, None, None, inf) if candidates is empty.
    """
    best = None
    best_diff = float("inf")
    for name, cfg, p in candidates:
        diff = abs(p - target)
        if diff < best_diff:
            best_diff = diff
            best = (name, cfg, p, diff)
    if best is None:
        return (None, None, None, float("inf"))
    return best


def pick_per_arch(candidates, target, arch_names):
    """Pick closest config for each architecture in arch_names."""
    result = {}
    for arch_name in arch_names:
        sub = [c for c in candidates if c[0] == arch_name]
        result[arch_name] = find_closest(sub, target)
    return result


def cfg_to_dict(cfg):
    d = {}
    for f in cfg.__dataclass_fields__:
        v = getattr(cfg, f)
        if isinstance(v, tuple):
            v = list(v)
        d[f] = v
    return d


def rebuild_adapter(name, cfg):
    """Re-instantiate the adapter for a chosen (name, cfg) so callers get a live model."""
    if name == "praxis_core":
        return PraxisV2CoreAdapter(cfg)
    if name == "mamba_core":
        return Mamba2CoreAdapter(cfg)
    if name == "retnet_core":
        return RetNetCoreAdapter(cfg)
    if name == "praxis_lm":
        return PraxisV2LMAdapter(cfg)
    if name == "mamba_lm":
        return Mamba2LMAdapter(cfg)
    if name == "retnet_lm":
        return RetNetLMAdapter(cfg)
    raise ValueError("unknown arch: %s" % name)


def main():
    base_out_a = r"D:\mink_files_updated_repo\benchmarks\praxis_v2_vs_mamba2_retnet\stage2\track_a"
    base_out_b = r"D:\mink_files_updated_repo\benchmarks\praxis_v2_vs_mamba2_retnet\stage2\track_b"
    os.makedirs(base_out_a, exist_ok=True)
    os.makedirs(base_out_b, exist_ok=True)

    core_cands = praxis_core_candidates() + mamba_core_candidates() + retnet_core_candidates()
    lm_cands = praxis_lm_candidates() + mamba_lm_candidates() + retnet_lm_candidates()

    print("Candidate counts: core=%d lm=%d" % (len(core_cands), len(lm_cands)))

    tiers = [
        ("small", 11000, 16000),
        ("medium", 30000, 42000),
        ("large", 70000, 100000),
    ]

    track_a_configs = {}
    track_a_report = {"tiers": [],
                      "tolerance_preferred": PREFERRED_TOL,
                      "tolerance_max": MAX_TOL,
                      "method": "actual_instantiated_parameters",
                      "note": "Track A matches architecture-core budgets (excludes embedding/output head)"}

    track_b_configs = {}
    track_b_report = {"tiers": [],
                      "tolerance_preferred": PREFERRED_TOL,
                      "tolerance_max": MAX_TOL,
                      "method": "actual_instantiated_parameters",
                      "note": "Track B matches total language-model budgets (includes embedding + head)"}

    for tier_name, target_core, target_total in tiers:
        print("=" * 60)
        print("TIER %s: target core=%d total=%d" % (tier_name, target_core, target_total))
        print("=" * 60)

        # ---- Track A: core matching ----
        core_entry = {"target": target_core, "architectures": {}}
        core_configs = {}
        all_pref = True
        all_max = True
        core_pick = pick_per_arch(core_cands, target_core, ARCH_NAMES_CORE)
        for arch_name in ARCH_NAMES_CORE:
            name, cfg, p, diff = core_pick[arch_name]
            if cfg is None:
                core_configs[arch_name] = {"available": False}
                core_entry["architectures"][arch_name] = {"available": False}
                all_pref = False
                all_max = False
                print("  %-12s NOT AVAILABLE" % arch_name)
                continue
            rel = diff / target_core
            core_configs[arch_name] = {
                "config": cfg_to_dict(cfg),
                "actual_parameters": p,
                "target": target_core,
                "abs_diff": diff,
                "rel_diff": rel,
                "within_1pct": rel <= PREFERRED_TOL,
                "within_3pct": rel <= MAX_TOL,
            }
            core_entry["architectures"][arch_name] = {
                "actual_parameters": p, "target": target_core, "abs_diff": diff,
                "rel_diff": rel, "within_1pct": rel <= PREFERRED_TOL,
                "within_3pct": rel <= MAX_TOL,
            }
            all_pref = all_pref and rel <= PREFERRED_TOL
            all_max = all_max and rel <= MAX_TOL
            print("  %-12s params=%-7d target=%-7d diff=%-7d rel=%.5f within1=%s within3=%s" % (
                arch_name, p, target_core, diff, rel, rel <= PREFERRED_TOL, rel <= MAX_TOL))
        core_entry["all_within_1pct"] = all_pref
        core_entry["all_within_3pct"] = all_max
        track_a_configs[tier_name] = core_configs
        track_a_report["tiers"].append(core_entry)

        # ---- Track B: total-model matching ----
        total_entry = {"target": target_total, "architectures": {}}
        total_configs = {}
        all_pref = True
        all_max = True
        total_pick = pick_per_arch(lm_cands, target_total, ARCH_NAMES_LM)
        for arch_name in ARCH_NAMES_LM:
            name, cfg, p, diff = total_pick[arch_name]
            if cfg is None:
                total_configs[arch_name] = {"available": False}
                total_entry["architectures"][arch_name] = {"available": False}
                all_pref = False
                all_max = False
                print("  %-12s NOT AVAILABLE" % arch_name)
                continue
            rel = diff / target_total
            total_configs[arch_name] = {
                "config": cfg_to_dict(cfg),
                "actual_parameters": p,
                "target": target_total,
                "abs_diff": diff,
                "rel_diff": rel,
                "within_1pct": rel <= PREFERRED_TOL,
                "within_3pct": rel <= MAX_TOL,
            }
            total_entry["architectures"][arch_name] = {
                "actual_parameters": p, "target": target_total, "abs_diff": diff,
                "rel_diff": rel, "within_1pct": rel <= PREFERRED_TOL,
                "within_3pct": rel <= MAX_TOL,
            }
            all_pref = all_pref and rel <= PREFERRED_TOL
            all_max = all_max and rel <= MAX_TOL
            print("  %-12s params=%-7d target=%-7d diff=%-7d rel=%.5f within1=%s within3=%s" % (
                arch_name, p, target_total, diff, rel, rel <= PREFERRED_TOL, rel <= MAX_TOL))
        total_entry["all_within_1pct"] = all_pref
        total_entry["all_within_3pct"] = all_max
        track_b_configs[tier_name] = total_configs
        track_b_report["tiers"].append(total_entry)

    # Write outputs
    with open(os.path.join(base_out_a, "configurations.json"), "w") as f:
        json.dump(track_a_configs, f, indent=2)
    with open(os.path.join(base_out_a, "parameter_report.json"), "w") as f:
        json.dump(track_a_report, f, indent=2)
    with open(os.path.join(base_out_b, "configurations.json"), "w") as f:
        json.dump(track_b_configs, f, indent=2)
    with open(os.path.join(base_out_b, "parameter_report.json"), "w") as f:
        json.dump(track_b_report, f, indent=2)

    print("\nWrote track_a configurations.json + parameter_report.json")
    print("Wrote track_b configurations.json + parameter_report.json")


if __name__ == "__main__":
    main()
