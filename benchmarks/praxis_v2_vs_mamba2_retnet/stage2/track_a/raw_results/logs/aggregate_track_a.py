import json, glob, os, time
import numpy as np
import torch

base = r'D:\mink_files_updated_repo\benchmarks\praxis_v2_vs_mamba2_retnet\stage2\track_a\raw_results\training'
out_dir = r'D:\mink_files_updated_repo\benchmarks\praxis_v2_vs_mamba2_retnet\stage2\track_a\raw_results'
os.makedirs(out_dir, exist_ok=True)

files = glob.glob(os.path.join(base, '*_seed*.json'))
results = {}
for f in files:
    d = json.load(open(f))
    results.setdefault(d['architecture'], {})[d['seed']] = d

agg = {"architectures": {}, "note": "Track A small tier, matched core budgets, 1000 steps, 3 seeds, CPU"}
for arch in ['PRAXIS v2', 'Mamba-2', 'RetNet']:
    seeds = results[arch]
    core_params = seeds[0]['core_parameter_count']
    interface_params = seeds[0]['interface_parameter_count']
    train_times = [seeds[s]['train_seconds'] for s in seeds]
    task_agg = {}
    for tname in seeds[0]['eval']:
        exacts = [seeds[s]['eval'][tname]['exact_match'] for s in seeds]
        toks = [seeds[s]['eval'][tname]['token_accuracy'] for s in seeds]
        losses = [seeds[s]['eval'][tname]['loss'] for s in seeds]
        task_agg[tname] = {
            "exact_match_mean": float(np.mean(exacts)),
            "exact_match_std": float(np.std(exacts)),
            "token_accuracy_mean": float(np.mean(toks)),
            "token_accuracy_std": float(np.std(toks)),
            "loss_mean": float(np.mean(losses)),
        }
    agg["architectures"][arch] = {
        "core_parameters": int(core_params),
        "interface_parameters": int(interface_params),
        "total_task_model_parameters": int(core_params + interface_params),
        "train_seconds_mean": float(np.mean(train_times)),
        "tasks": task_agg,
    }

with open(os.path.join(out_dir, "track_a_aggregated.json"), "w") as f:
    json.dump(agg, f, indent=2)
print("Saved track_a_aggregated.json")
print(json.dumps({a: v["core_parameters"] for a, v in agg["architectures"].items()}, indent=2))

# ---- Timing / memory benchmark (section 7.8) ----
import sys
sys.path.insert(0, r'D:\mink_files_updated_repo\benchmarks\praxis_v2_vs_mamba2_retnet\stage2\track_a')
sys.path.insert(0, r'D:\mink_files_updated_repo\benchmarks\praxis_v2_vs_mamba2_retnet\stage2\common')
from task_model import TaskLM
from benchmark_interface import (
    PraxisV2CoreConfig, Mamba2CoreConfig, RetNetCoreConfig,
)

configs = {
    "PRAXIS v2": PraxisV2CoreConfig(d_model=16, layers=4, query_heads=2, kv_heads=1, ffn_hidden=32, ffn_hidden_shared=32, ctx_rank=8, chunk_size=4),
    "Mamba-2": Mamba2CoreConfig(d_model=36, d_state=32, d_conv=4, expand=2, headdim=8, ngroups=1, chunk_size=4),
    "RetNet": RetNetCoreConfig(embed_dim=48, value_dim=48, num_heads=2, recurrent_chunk_size=4),
}

timing = {}
for arch, cfg in configs.items():
    torch.manual_seed(0)
    model = TaskLM(arch, cfg, task_vocab_size=64, seed=0)
    model.eval()
    x = torch.randint(0, 64, (2, 32))
    # warmup
    with torch.no_grad():
        for _ in range(5):
            _ = model(x)
    # timed forward
    t0 = time.perf_counter()
    n_fwd = 50
    with torch.no_grad():
        for _ in range(n_fwd):
            out = model(x)
    t_fwd = (time.perf_counter() - t0) / n_fwd
    # timed forward+backward
    model.train()
    t0 = time.perf_counter()
    n_bw = 20
    import torch.nn.functional as F
    for _ in range(n_bw):
        opt = torch.optim.SGD(model.parameters(), lr=0.01)  # not actually used
        logits = model(x)
        loss = F.cross_entropy(logits[:, -1], torch.randint(0, 64, (2,)))
        loss.backward()
        model.zero_grad(set_to_none=True)
    t_bw = (time.perf_counter() - t0) / n_bw
    timing[arch] = {
        "forward_ms": float(t_fwd * 1000),
        "forward_backward_ms": float(t_bw * 1000),
        "core_parameters": int(model.core_params),
        "interface_parameters": int(model.interface_params),
    }
    print("%-10s forward=%.2fms fwd+bwd=%.2fms core=%d interface=%d" % (
        arch, timing[arch]["forward_ms"], timing[arch]["forward_backward_ms"],
        model.core_params, model.interface_params))

with open(os.path.join(out_dir, "track_a_timing.json"), "w") as f:
    json.dump(timing, f, indent=2)
print("Saved track_a_timing.json")
