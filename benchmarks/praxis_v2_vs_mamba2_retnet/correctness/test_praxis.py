"""Stage 1 correctness tests for PRAXIS v2 (Objective 6).

Tests 10.1 (basic forward) and 10.2 (backward) for the PRAXIS v2 complete model,
plus 10.8 (numerical stability) spot checks.

All tests run on CPU with a tiny conservative configuration. Each test records a
machine-readable result (architecture, version, source, config, input shape,
precision, thread count, PASS/FAIL/BLOCKED, measurements).

Source under test (FROZEN, unmodified):
  D:\\mink_research\\mink_prism_total_redesign_20261207\\phase_ix\\src\\praxis_v2.py
  commit/version: phase_ix (frozen)
"""

from __future__ import annotations

import sys
import time

import torch

sys.path.insert(0, r"D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet")
from adapters.praxis_v2_adapter import PRAXISV2Adapter, PRAXISV2Config  # noqa: E402
from correctness.test_runner import (  # noqa: E402
    ResultRecorder, TestResult, check_finite, grads_ok,
    PRAXIS_SOURCE,
)

TINY_CFG = dict(
    vocab_size=16, d_model=8, layers=4, query_heads=2, kv_heads=1,
    ffn_hidden=16, ffn_hidden_shared=16, ctx_rank=4, chunk_size=4,
    max_context=64, backend="math",
    schedule=("anchor_kv", "anchor_shared", "kram", "kram"),
)

PRECISION = "float32"
THREADS = torch.get_num_threads()


def _make_result(recorder, test_name, configuration, input_shape, seq_len,
                 result, message, measurements, start):
    return TestResult(
        test_name=test_name,
        architecture="PRAXIS v2",
        architecture_version="phase_ix (frozen)",
        source=PRAXIS_SOURCE,
        source_commit=None,
        configuration=dict(configuration),
        input_shape=list(input_shape),
        sequence_length=seq_len,
        precision=PRECISION,
        cpu_threads=THREADS,
        test_script="correctness/test_praxis.py",
        result=result,
        message=message,
        measurements=measurements,
        duration_seconds=time.perf_counter() - start,
    )


def test_basic_forward(recorder):
    """10.1 Basic forward correctness."""
    start = time.perf_counter()
    try:
        cfg = PRAXISV2Config(**TINY_CFG)
        cfg.validate()
        model = PRAXISV2Adapter(cfg)
        B, T = 2, 5
        tok = torch.randint(0, cfg.vocab_size, (B, T))
        logits = model.forward(tok)
        ok_shape = tuple(logits.shape) == (B, T, cfg.vocab_size)
        finite, max_abs, mean_abs = check_finite(logits, "logits")
        loss = model.compute_loss(tok)
        loss_finite = torch.isfinite(loss).all().item()
        n_params = sum(p.numel() for p in model.parameters())
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        passed = ok_shape and finite and loss_finite and n_params > 0
        recorder.record(_make_result(
            recorder, "praxis_basic_forward", TINY_CFG, (B, T, cfg.vocab_size), T,
            "PASS" if passed else "FAIL",
            "forward shape=%s finite=%s loss_finite=%s params=%d" % (
                tuple(logits.shape), finite, loss_finite, n_params),
            dict(output_shape=list(logits.shape), max_output_abs=max_abs,
                 mean_output_abs=mean_abs, loss=loss.item(),
                 loss_finite=bool(loss_finite), total_parameters=n_params,
                 trainable_parameters=n_trainable, output_shape_ok=bool(ok_shape)), start))
    except Exception as e:  # noqa: BLE001
        recorder.record(_make_result(
            recorder, "praxis_basic_forward", TINY_CFG, (2, 5, 16), 5,
            "FAIL", "exception: %r" % (e,), {}, start))


def test_backward(recorder):
    """10.2 Backward correctness."""
    start = time.perf_counter()
    try:
        cfg = PRAXISV2Config(**TINY_CFG)
        model = PRAXISV2Adapter(cfg)
        B, T = 2, 5
        tok = torch.randint(0, cfg.vocab_size, (B, T))
        model.zero_grad()
        loss = model.compute_loss(tok)
        loss.backward()
        all_finite, n_total, n_missing, max_grad, zero_names = grads_ok(model.model)
        n_zero = len(zero_names)
        passed = all_finite and n_missing == 0 and n_total > 0
        recorder.record(_make_result(
            recorder, "praxis_backward", TINY_CFG, (B, T, cfg.vocab_size), T,
            "PASS" if passed else "FAIL",
            "grads_finite=%s total=%d missing=%d zero=%d max_grad=%.3e" % (
                all_finite, n_total, n_missing, n_zero, max_grad),
            dict(all_grads_finite=bool(all_finite), n_params_with_grad=n_total,
                 n_missing_grads=n_missing, n_zero_grads=n_zero,
                 max_grad_abs=max_grad, zero_grad_names=zero_names,
                 loss=loss.item()), start))
    except Exception as e:  # noqa: BLE001
        recorder.record(_make_result(
            recorder, "praxis_backward", TINY_CFG, (2, 5, 16), 5,
            "FAIL", "exception: %r" % (e,), {}, start))


def test_numerical_stability(recorder):
    """10.8 Numerical stability spot checks (PRAXIS v2)."""
    start = time.perf_counter()
    try:
        cfg = PRAXISV2Config(**TINY_CFG)
        model = PRAXISV2Adapter(cfg)
        B, T = 2, 5
        cases = {
            "normal": torch.randint(0, cfg.vocab_size, (B, T)),
            "constant": torch.full((B, T), 3, dtype=torch.long),
            "zeros": torch.zeros(B, T, dtype=torch.long),
            "max_tok": torch.full((B, T), cfg.vocab_size - 1, dtype=torch.long),
        }
        worst = 0.0
        nan_incidents = 0
        details = {}
        for name, tok in cases.items():
            model.zero_grad()
            logits = model.forward(tok)
            finite, max_abs, mean_abs = check_finite(logits, name)
            if not finite:
                nan_incidents += 1
            worst = max(worst, max_abs)
            loss = model.compute_loss(tok)
            loss.backward()
            all_finite, _, n_missing, max_grad, _ = grads_ok(model.model)
            if not all_finite:
                nan_incidents += 1
            details[name] = dict(max_output_abs=max_abs, mean_output_abs=mean_abs,
                                 output_finite=bool(finite), max_grad_abs=max_grad,
                                 grads_finite=bool(all_finite), missing_grads=n_missing)
        passed = nan_incidents == 0
        recorder.record(_make_result(
            recorder, "praxis_numerical_stability", TINY_CFG, (B, T, cfg.vocab_size), T,
            "PASS" if passed else "FAIL",
            "stability over %d input cases; nan_incidents=%d worst_output_abs=%.3e" % (
                len(cases), nan_incidents, worst),
            dict(nan_incidents=nan_incidents, worst_output_abs=worst, cases=details), start))
    except Exception as e:  # noqa: BLE001
        recorder.record(_make_result(
            recorder, "praxis_numerical_stability", TINY_CFG, (2, 5, 16), 5,
            "FAIL", "exception: %r" % (e,), {}, start))


def run_all(out_dir):
    recorder = ResultRecorder(out_dir, "correctness/test_praxis.py")
    test_basic_forward(recorder)
    test_backward(recorder)
    test_numerical_stability(recorder)
    return recorder.save_summary()


if __name__ == "__main__":
    run_all(r"D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet\raw_results\correctness")
    print("test_praxis.py done")
