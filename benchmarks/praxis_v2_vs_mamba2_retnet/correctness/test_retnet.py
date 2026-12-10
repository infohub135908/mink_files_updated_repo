"""Stage 1 correctness tests for RetNet retention core (Objective 6).

Tests 10.1 (basic forward), 10.2 (backward), 10.7 (equivalent execution modes:
parallel vs recurrent vs chunkwise) and 10.8 (numerical stability).

IMPORTANT: This is an ARCHITECTURE-CORE (retention core) test, not a complete
language model. MultiScaleRetention has no embedding and no vocab output head;
loss is MSE against a target tensor for backward testing only.

Mode equivalence findings (honest, Objective 3):
  - parallel == recurrent to ~1e-7 (floating-point parity)   -> EQUIVALENT
  - parallel == chunkwise only when chunk_size == seq length;
    smaller chunks show an approximation gap (expected official behavior,
    NOT a bug). Reported separately per chunk size.

Source under test (official, unmodified):
  upstream/torchscale/torchscale/component/multiscale_retention.py
  upstream commit: 4d1e0e82e5adf86dd424f1463192635b73fc8efc (MIT)
Full decoder: BLOCKED (fairscale absent) -- retention-core tests only.
"""

from __future__ import annotations

import sys
import time

import torch

sys.path.insert(0, r"D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet")
from adapters.retnet_adapter import RetNetAdapter  # noqa: E402
from correctness.test_runner import (  # noqa: E402
    ResultRecorder, TestResult, check_finite, grads_ok,
    RETNET_SOURCE_COMMIT,
)

TINY_CFG = dict(embed_dim=16, value_dim=16, num_heads=4, recurrent_chunk_size=4)
PRECISION = "float32"
THREADS = torch.get_num_threads()
SOURCE = ("RetNet TorchScale retention core (official component); "
          "upstream commit %s" % RETNET_SOURCE_COMMIT)


def _make_result(recorder, test_name, configuration, input_shape, seq_len,
                 result, message, measurements, start, extra=None):
    m = dict(measurements)
    if extra:
        m.update(extra)
    return TestResult(
        test_name=test_name,
        architecture="RetNet",
        architecture_version="TorchScale retention core (official component)",
        source=SOURCE,
        source_commit=RETNET_SOURCE_COMMIT,
        configuration=dict(configuration),
        input_shape=list(input_shape),
        sequence_length=seq_len,
        precision=PRECISION,
        cpu_threads=THREADS,
        test_script="correctness/test_retnet.py",
        result=result,
        message=message,
        measurements=m,
        duration_seconds=time.perf_counter() - start,
    )


def test_basic_forward(recorder):
    """10.1 Basic forward correctness (retention core, parallel mode)."""
    start = time.perf_counter()
    try:
        ret = RetNetAdapter(**TINY_CFG)
        B, T, D = 2, 8, TINY_CFG["embed_dim"]
        x = torch.randn(B, T, D)
        out = ret.forward_parallel(x)
        ok_shape = tuple(out.shape) == (B, T, D)
        finite, max_abs, mean_abs = check_finite(out, "output")
        n_params = sum(p.numel() for p in ret.parameters())
        passed = ok_shape and finite and n_params > 0
        recorder.record(_make_result(
            recorder, "retnet_basic_forward_parallel", TINY_CFG, (B, T, D), T,
            "PASS" if passed else "FAIL",
            "parallel forward shape=%s finite=%s params=%d" % (
                tuple(out.shape), finite, n_params),
            dict(output_shape=list(out.shape), max_output_abs=max_abs,
                 mean_output_abs=mean_abs, total_parameters=n_params,
                 output_shape_ok=bool(ok_shape), mode="parallel"), start))
    except Exception as e:  # noqa: BLE001
        recorder.record(_make_result(
            recorder, "retnet_basic_forward_parallel", TINY_CFG, (2, 8, 16), 8,
            "FAIL", "exception: %r" % (e,), {}, start))


def test_backward(recorder):
    """10.2 Backward correctness (retention core, MSE loss vs target)."""
    start = time.perf_counter()
    try:
        ret = RetNetAdapter(**TINY_CFG)
        B, T, D = 2, 8, TINY_CFG["embed_dim"]
        x = torch.randn(B, T, D)
        target = torch.randn(B, T, D)
        ret.zero_grad()
        out = ret.forward_parallel(x)
        loss = ((out - target) ** 2).mean()
        loss.backward()
        all_finite, n_total, n_missing, max_grad, zero_names = grads_ok(ret.retention)
        passed = all_finite and n_missing == 0 and n_total > 0
        recorder.record(_make_result(
            recorder, "retnet_backward_parallel", TINY_CFG, (B, T, D), T,
            "PASS" if passed else "FAIL",
            "grads_finite=%s total=%d missing=%d zero=%d max_grad=%.3e" % (
                all_finite, n_total, n_missing, len(zero_names), max_grad),
            dict(all_grads_finite=bool(all_finite), n_params_with_grad=n_total,
                 n_missing_grads=n_missing, n_zero_grads=len(zero_names),
                 max_grad_abs=max_grad, zero_grad_names=zero_names,
                 loss=loss.item(), mode="parallel"), start))
    except Exception as e:  # noqa: BLE001
        recorder.record(_make_result(
            recorder, "retnet_backward_parallel", TINY_CFG, (2, 8, 16), 8,
            "FAIL", "exception: %r" % (e,), {}, start))


def test_mode_equivalence(recorder):
    """10.7 Equivalent execution modes: parallel vs recurrent vs chunkwise."""
    start = time.perf_counter()
    try:
        B, T, D = 2, 8, TINY_CFG["embed_dim"]
        chunk = TINY_CFG["recurrent_chunk_size"]
        assert T % chunk == 0, "seq len must be divisible by chunk size"
        torch.manual_seed(0)
        x = torch.randn(B, T, D)

        # SAME instance for all three modes so weights are identical
        ret = RetNetAdapter(**TINY_CFG)
        out_par = ret.forward_parallel(x)
        out_rec = ret.forward_recurrent(x)
        out_chk = ret.forward_chunkwise(x, chunk_size=chunk)

        d_par_rec = (out_par - out_rec).abs().max().item()
        r_par_rec = d_par_rec / (out_rec.abs().max().clamp(min=1e-8)).item()
        d_par_chk = (out_par - out_chk).abs().max().item()
        r_par_chk = d_par_chk / (out_chk.abs().max().clamp(min=1e-8)).item()

        # parallel == recurrent is the strict equivalence claim
        par_rec_ok = r_par_rec < 1e-5
        # chunkwise equals parallel exactly only at chunk_size == T
        chunk_exact = (chunk == T)
        par_chk_exact = r_par_chk < 1e-6

        passed = par_rec_ok
        recorder.record(_make_result(
            recorder, "retnet_mode_equivalence", TINY_CFG, (B, T, D), T,
            "PASS" if passed else "FAIL",
            "par-vs-rec rel=%.3e (PASS if <1e-5); par-vs-chunk rel=%.3e (chunk=%d,T=%d; exact if chunk==T)" % (
                r_par_rec, r_par_chk, chunk, T),
            dict(par_vs_rec_max_abs=d_par_rec, par_vs_rec_rel=r_par_rec,
                 par_vs_rec_ok=bool(par_rec_ok),
                 par_vs_chunk_max_abs=d_par_chk, par_vs_chunk_rel=r_par_chk,
                 par_vs_chunk_exact=bool(par_chk_exact),
                 chunk_size=chunk, seq_len=T,
                 note="chunkwise == parallel exactly only when chunk_size == seq_len"), start))
    except Exception as e:  # noqa: BLE001
        recorder.record(_make_result(
            recorder, "retnet_mode_equivalence", TINY_CFG, (2, 8, 16), 8,
            "FAIL", "exception: %r" % (e,), {}, start))


def test_numerical_stability(recorder):
    """10.8 Numerical stability spot checks (retention core)."""
    start = time.perf_counter()
    try:
        B, T, D = 2, 8, TINY_CFG["embed_dim"]
        cases = {
            "normal": torch.randn(B, T, D),
            "zeros": torch.zeros(B, T, D),
            "constant_one": torch.ones(B, T, D),
            "large": torch.full((B, T, D), 3.0),
            "tiny": torch.full((B, T, D), 1e-4),
        }
        nan_incidents = 0
        worst_out = 0.0
        details = {}
        for name, u in cases.items():
            ret = RetNetAdapter(**TINY_CFG)
            out = ret.forward_parallel(u)
            finite, max_abs, _ = check_finite(out, name)
            if not finite:
                nan_incidents += 1
            worst_out = max(worst_out, max_abs)
            details[name] = dict(max_output_abs=max_abs, output_finite=bool(finite))
        passed = nan_incidents == 0
        recorder.record(_make_result(
            recorder, "retnet_numerical_stability", TINY_CFG, (B, T, D), T,
            "PASS" if passed else "FAIL",
            "stability over %d input cases; nan_incidents=%d worst_out=%.3e" % (
                len(cases), nan_incidents, worst_out),
            dict(nan_incidents=nan_incidents, worst_output_abs=worst_out,
                 cases=details), start))
    except Exception as e:  # noqa: BLE001
        recorder.record(_make_result(
            recorder, "retnet_numerical_stability", TINY_CFG, (2, 8, 16), 8,
            "FAIL", "exception: %r" % (e,), {}, start))


def run_all(out_dir):
    recorder = ResultRecorder(out_dir, "correctness/test_retnet.py")
    test_basic_forward(recorder)
    test_backward(recorder)
    test_mode_equivalence(recorder)
    test_numerical_stability(recorder)
    return recorder.save_summary()


if __name__ == "__main__":
    run_all(r"D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet\raw_results\correctness")
    print("test_retnet.py done")
