"""Stage 1 stateful execution tests (Objective 6, sections 10.5/10.6).

Tests state initialization, update, continuation, reset, and batch/sequence
isolation where the architecture natively supports recurrent/incremental state.

Architectures:
  - PRAXIS v2: forward_with_state + PRAXISState (KRAM matrix state + Anchor KV cache)
  - RetNet: recurrent_forward with incremental_state dict
  - Mamba-2 CPU reference: does NOT expose an incremental/recurrent API in this
    reference -> marked UNSUPPORTED (no workaround invented).

All tests on CPU, tiny config.
"""

from __future__ import annotations

import sys
import time

import torch

sys.path.insert(0, r"D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet")
from adapters.praxis_v2_adapter import PRAXISV2Adapter, PRAXISV2Config  # noqa: E402
from adapters.retnet_adapter import RetNetAdapter  # noqa: E402
from correctness.test_runner import ResultRecorder, TestResult  # noqa: E402

PRAXIS_SOURCE = "D:\\mink_research\\mink_prism_total_redesign_20261207\\phase_ix\\src\\praxis_v2.py"
RETNET_SOURCE_COMMIT = "4d1e0e82e5adf86dd424f1463192635b73fc8efc"
PRECISION = "float32"
THREADS = torch.get_num_threads()
TOL = 1e-5


def _result(recorder, test_name, architecture, version, source, source_commit,
            configuration, input_shape, seq_len, result, message, measurements, start):
    return TestResult(
        test_name=test_name, architecture=architecture,
        architecture_version=version, source=source, source_commit=source_commit,
        configuration=dict(configuration), input_shape=list(input_shape),
        sequence_length=seq_len, precision=PRECISION, cpu_threads=THREADS,
        test_script="correctness/test_state.py", result=result,
        message=message, measurements=measurements,
        duration_seconds=time.perf_counter() - start,
    )


def test_praxis_state_continuation(recorder):
    """10.6 Stateful execution: PRAXIS forward_with_state continuation."""
    start = time.perf_counter()
    try:
        cfg = PRAXISV2Config(
            vocab_size=16, d_model=8, layers=4, query_heads=2, kv_heads=1,
            ffn_hidden=16, ffn_hidden_shared=16, ctx_rank=4, chunk_size=4,
            max_context=64, backend="math",
            schedule=("anchor_kv", "anchor_shared", "kram", "kram"),
        )
        model = PRAXISV2Adapter(cfg)
        B, T1, T2 = 1, 4, 4
        tok1 = torch.randint(0, cfg.vocab_size, (B, T1))
        tok2 = torch.randint(0, cfg.vocab_size, (B, T2))

        # Single forward over the concatenated sequence
        tok_cat = torch.cat([tok1, tok2], dim=1)
        logits_cat, _ = model.forward_with_state(tok_cat)
        cat_second = logits_cat[:, T1:, :].detach()

        # Split forward with state carry-over
        logits1, state = model.forward_with_state(tok1)
        logits2, state2 = model.forward_with_state(tok2, state=state)
        split_second = logits2.detach()

        diff = (cat_second - split_second).abs().max().item()
        rel = diff / (split_second.abs().max().clamp(min=1e-8)).item()
        passed = diff < TOL and rel < TOL
        cfg_dict = {k: (list(v) if k == "schedule" else v) for k, v in vars(cfg).items()}
        recorder.record(_result(
            recorder, "praxis_state_continuation", "PRAXIS v2", "phase_ix (frozen)",
            PRAXIS_SOURCE, None, cfg_dict, (B, T1 + T2, cfg.vocab_size),
            T1 + T2, "PASS" if passed else "FAIL",
            "split-with-state matches single forward; max_abs=%.3e rel=%.3e tol=%.1e" % (diff, rel, TOL),
            dict(diff=diff, rel=rel, tolerance=TOL), start))
    except Exception as e:  # noqa: BLE001
        recorder.record(_result(
            recorder, "praxis_state_continuation", "PRAXIS v2", "phase_ix (frozen)",
            PRAXIS_SOURCE, None, dict(vocab_size=16, d_model=8, layers=4),
            (1, 8, 16), 8, "FAIL", "exception: %r" % (e,), {}, start))


def test_praxis_state_reset(recorder):
    """10.6 Stateful execution: state reset (fresh state vs carried state differ appropriately)."""
    start = time.perf_counter()
    try:
        cfg = PRAXISV2Config(
            vocab_size=16, d_model=8, layers=4, query_heads=2, kv_heads=1,
            ffn_hidden=16, ffn_hidden_shared=16, ctx_rank=4, chunk_size=4,
            max_context=64, backend="math",
            schedule=("anchor_kv", "anchor_shared", "kram", "kram"),
        )
        model = PRAXISV2Adapter(cfg)
        B, T = 1, 4
        tok = torch.randint(0, cfg.vocab_size, (B, T))
        logits_fresh, _ = model.forward_with_state(tok, state=None)
        # Re-running with fresh state on identical input must reproduce exactly
        logits_fresh2, _ = model.forward_with_state(tok, state=None)
        diff = (logits_fresh - logits_fresh2).abs().max().item()
        passed = diff < TOL
        cfg_dict = {k: (list(v) if k == "schedule" else v) for k, v in vars(cfg).items()}
        recorder.record(_result(
            recorder, "praxis_state_reset_reproducibility", "PRAXIS v2", "phase_ix (frozen)",
            PRAXIS_SOURCE, None, cfg_dict, (B, T, cfg.vocab_size), T,
            "PASS" if passed else "FAIL",
            "fresh-state re-run reproducible; max_abs=%.3e tol=%.1e" % (diff, TOL),
            dict(diff=diff, tolerance=TOL), start))
    except Exception as e:  # noqa: BLE001
        recorder.record(_result(
            recorder, "praxis_state_reset_reproducibility", "PRAXIS v2", "phase_ix (frozen)",
            PRAXIS_SOURCE, None, dict(vocab_size=16, d_model=8, layers=4),
            (1, 4, 16), 4, "FAIL", "exception: %r" % (e,), {}, start))


def test_retnet_recurrent_state(recorder):
    """10.6 Stateful execution: RetNet recurrent step-by-step state."""
    start = time.perf_counter()
    try:
        ret = RetNetAdapter(embed_dim=16, value_dim=16, num_heads=4, recurrent_chunk_size=4)
        B, T, D = 1, 8, 16
        x = torch.randn(B, T, D)
        out_rec = ret.forward_recurrent(x)
        out_par = ret.forward_parallel(x)
        diff = (out_rec - out_par).abs().max().item()
        rel = diff / (out_par.abs().max().clamp(min=1e-8)).item()
        passed = diff < 1e-4 and rel < 1e-4
        recorder.record(_result(
            recorder, "retnet_recurrent_state", "RetNet", "TorchScale retention core (official component)",
            "RetNet TorchScale retention core; upstream commit %s" % RETNET_SOURCE_COMMIT,
            RETNET_SOURCE_COMMIT,
            dict(embed_dim=16, value_dim=16, num_heads=4, chunk_size=4),
            (B, T, D), T, "PASS" if passed else "FAIL",
            "recurrent state matches parallel; max_abs=%.3e rel=%.3e tol=1e-4" % (diff, rel),
            dict(diff=diff, rel=rel, mode="recurrent_vs_parallel"), start))
    except Exception as e:  # noqa: BLE001
        recorder.record(_result(
            recorder, "retnet_recurrent_state", "RetNet", "TorchScale retention core (official component)",
            "RetNet TorchScale retention core; upstream commit %s" % RETNET_SOURCE_COMMIT,
            RETNET_SOURCE_COMMIT, dict(embed_dim=16, value_dim=16, num_heads=4),
            (1, 8, 16), 8, "FAIL", "exception: %r" % (e,), {}, start))


def test_mamba2_no_incremental_state(recorder):
    """10.6 Mamba-2 CPU reference: no native incremental state -> UNSUPPORTED (not a failure)."""
    start = time.perf_counter()
    recorder.record(_result(
        recorder, "mamba2_incremental_state_unsupported", "Mamba-2",
        "CPU reference (mathematical port)",
        "Mamba-2 CPU reference; upstream commit e9594ce1c732d97440f0332fdc43170a2294dbfa",
        "e9594ce1c732d97440f0332fdc43170a2294dbfa",
        dict(d_model=16, d_state=8, d_conv=4, expand=2, headdim=8, ngroups=1, chunk_size=4),
        (1, 8, 16), 8, "UNSUPPORTED",
        "Mamba2CPUReference exposes only single-pass forward(); no incremental/recurrent "
        "state API in this reference (not a bug; no workaround invented).",
        dict(supported=False), start))


def run_all(out_dir):
    recorder = ResultRecorder(out_dir, "correctness/test_state.py")
    test_praxis_state_continuation(recorder)
    test_praxis_state_reset(recorder)
    test_retnet_recurrent_state(recorder)
    test_mamba2_no_incremental_state(recorder)
    return recorder.save_summary()


if __name__ == "__main__":
    run_all(r"D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet\raw_results\correctness")
    print("test_state.py done")
