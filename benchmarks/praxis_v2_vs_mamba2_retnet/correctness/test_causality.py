"""Stage 1 causality tests (Objective 6, section 10.3).

Tests whether changing FUTURE input tokens affects EARLIER causal outputs, for
each architecture's intended causal execution path.

Method: run forward, record output at early position i; perturb a future token
at position k > i (and variants: several future tokens, entire future suffix,
multiple sequence lengths); re-run; earlier outputs must remain unchanged within
tolerance.

Causality expectations (intended causal path):
  - PRAXIS v2 (complete model): Anchor blocks use explicit causal mask
    (q_pos >= k_pos); KRAM is strictly causal. -> causal.
  - Mamba-2 CPU reference (mixer core): depthwise causal conv + causal SSD scan.
    -> causal.
  - RetNet retention core: parallel mode uses causal decay mask; recurrent mode
    is inherently causal. -> causal.

All tests on CPU, tiny config.
"""

from __future__ import annotations

import sys
import time

import torch

sys.path.insert(0, r"D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet")
from adapters.praxis_v2_adapter import PRAXISV2Adapter, PRAXISV2Config  # noqa: E402
from adapters.mamba2_cpu_reference import Mamba2CPUReference  # noqa: E402
from adapters.retnet_adapter import RetNetAdapter  # noqa: E402
from correctness.test_runner import ResultRecorder, TestResult  # noqa: E402

PRAXIS_SOURCE = r"D:\mink_research\mink_prism_total_redesign_20261207\phase_ix\src\praxis_v2.py"
MAMBA2_SOURCE_COMMIT = "e9594ce1c732d97440f0332fdc43170a2294dbfa"
RETNET_SOURCE_COMMIT = "4d1e0e82e5adf86dd424f1463192635b73fc8efc"
PRECISION = "float32"
THREADS = torch.get_num_threads()
TOL = 1e-5  # causal outputs must match within this absolute tolerance


def _result(recorder, test_name, architecture, version, source, source_commit,
            configuration, input_shape, seq_len, result, message, measurements, start):
    return TestResult(
        test_name=test_name, architecture=architecture,
        architecture_version=version, source=source, source_commit=source_commit,
        configuration=dict(configuration), input_shape=list(input_shape),
        sequence_length=seq_len, precision=PRECISION, cpu_threads=THREADS,
        test_script="correctness/test_causality.py", result=result,
        message=message, measurements=measurements,
        duration_seconds=time.perf_counter() - start,
    )


def _set(tokens, pos, value):
    """Set position `pos` of a [B, T] or [B, T, D] tensor to `value`."""
    if tokens.ndim == 2:
        tokens[:, pos] = value
    else:
        tokens[:, pos, :] = value


def _perturb_and_compare(forward_fn, tokens, perturb_positions, perturb_value, early_pos):
    """Run forward on original and on future-perturbed copy; compare early output.

    perturb_value is broadcast to every perturbed position (scalar).
    """
    out_orig = forward_fn(tokens)
    early_orig = out_orig[:, early_pos, :].detach().clone()
    tokens_p = tokens.clone()
    for pos in perturb_positions:
        _set(tokens_p, pos, perturb_value)
    out_pert = forward_fn(tokens_p)
    early_pert = out_pert[:, early_pos, :].detach().clone()
    diff = (early_orig - early_pert).abs().max().item()
    rel = diff / (early_orig.abs().max().clamp(min=1e-8)).item()
    return diff, rel, tuple(out_orig.shape)


def test_praxis_causality(recorder):
    cfg = PRAXISV2Config(
        vocab_size=16, d_model=8, layers=4, query_heads=2, kv_heads=1,
        ffn_hidden=16, ffn_hidden_shared=16, ctx_rank=4, chunk_size=4,
        max_context=64, backend="math",
        schedule=("anchor_kv", "anchor_shared", "kram", "kram"),
    )
    model = PRAXISV2Adapter(cfg)
    results = []
    for T in [5, 8]:
        B = 1
        tok = torch.randint(0, cfg.vocab_size, (B, T))
        early_pos = 0
        diff, rel, _ = _perturb_and_compare(
            model.forward, tok, [T - 1], cfg.vocab_size - 1, early_pos)
        results.append((T, "perturb_final", diff, rel))
        tok2 = torch.randint(0, cfg.vocab_size, (B, T))
        diff2, rel2, _ = _perturb_and_compare(
            model.forward, tok2, list(range(early_pos + 1, T)), 9, early_pos)
        results.append((T, "perturb_future_suffix", diff2, rel2))
    worst = max(max(d, r) for _, _, d, r in results)
    passed = all(d < TOL and r < TOL for _, _, d, r in results)
    cfg_dict = {k: (list(v) if k == "schedule" else v) for k, v in vars(cfg).items()}
    recorder.record(_result(
        recorder, "causality_praxis", "PRAXIS v2", "phase_ix (frozen)", PRAXIS_SOURCE, None,
        cfg_dict,
        (1, 8, cfg.vocab_size), 8,
        "PASS" if passed else "FAIL",
        "earlier outputs unchanged under future perturbation; worst max_abs=%.3e worst_rel=%.3e tol=%.1e" % (
            worst, worst, TOL),
        dict(results=results, tolerance=TOL, all_pass=bool(passed)), time.perf_counter()))


def test_mamba2_causality(recorder):
    m = Mamba2CPUReference(d_model=16, d_state=8, d_conv=4, expand=2, headdim=8, ngroups=1, chunk_size=4)
    results = []
    for L in [5, 8]:
        B, D = 1, 16
        u = torch.randn(B, L, D)
        early_pos = 0
        diff, rel, _ = _perturb_and_compare(
            m.forward, u, [L - 1], 5.0, early_pos)
        results.append((L, "perturb_final", diff, rel))
        u2 = torch.randn(B, L, D)
        diff2, rel2, _ = _perturb_and_compare(
            m.forward, u2, list(range(1, L)), -3.0, early_pos)
        results.append((L, "perturb_future_suffix", diff2, rel2))
    worst = max(max(d, r) for _, _, d, r in results)
    passed = all(d < TOL and r < TOL for _, _, d, r in results)
    recorder.record(_result(
        recorder, "causality_mamba2", "Mamba-2", "CPU reference (mathematical port)",
        "Mamba-2 CPU reference; upstream commit %s" % MAMBA2_SOURCE_COMMIT,
        MAMBA2_SOURCE_COMMIT,
        dict(d_model=16, d_state=8, d_conv=4, expand=2, headdim=8, ngroups=1, chunk_size=4),
        (1, 8, 16), 8,
        "PASS" if passed else "FAIL",
        "earlier outputs unchanged under future perturbation; worst max_abs=%.3e worst_rel=%.3e tol=%.1e" % (
            worst, worst, TOL),
        dict(results=results, tolerance=TOL, all_pass=bool(passed)), time.perf_counter()))


def test_retnet_causality(recorder):
    ret = RetNetAdapter(embed_dim=16, value_dim=16, num_heads=4, recurrent_chunk_size=4)
    results = []
    for T in [5, 8]:
        B, D = 1, 16
        x = torch.randn(B, T, D)
        early_pos = 0
        diff, rel, _ = _perturb_and_compare(
            ret.forward_parallel, x, [T - 1], 5.0, early_pos)
        results.append((T, "parallel perturb_final", diff, rel))
        x2 = torch.randn(B, T, D)
        diff2, rel2, _ = _perturb_and_compare(
            ret.forward_parallel, x2, list(range(1, T)), -3.0, early_pos)
        results.append((T, "parallel perturb_future_suffix", diff2, rel2))
    worst = max(max(d, r) for _, _, d, r in results)
    passed = all(d < TOL and r < TOL for _, _, d, r in results)
    recorder.record(_result(
        recorder, "causality_retnet", "RetNet", "TorchScale retention core (official component)",
        "RetNet TorchScale retention core; upstream commit %s" % RETNET_SOURCE_COMMIT,
        RETNET_SOURCE_COMMIT,
        dict(embed_dim=16, value_dim=16, num_heads=4, chunk_size=4),
        (1, 8, 16), 8,
        "PASS" if passed else "FAIL",
        "earlier outputs unchanged under future perturbation (parallel mode); worst max_abs=%.3e worst_rel=%.3e tol=%.1e" % (
            worst, worst, TOL),
        dict(results=results, tolerance=TOL, all_pass=bool(passed), mode="parallel"), time.perf_counter()))


def run_all(out_dir):
    recorder = ResultRecorder(out_dir, "correctness/test_causality.py")
    test_praxis_causality(recorder)
    test_mamba2_causality(recorder)
    test_retnet_causality(recorder)
    return recorder.save_summary()


if __name__ == "__main__":
    run_all(r"D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet\raw_results\correctness")
    print("test_causality.py done")
