"""Equivalence tests for the Mamba-2 incremental-state CPU reference.

Mandatory gate (Stage 2 prompt, Requirement 3):
  Compare a full-sequence forward pass against:
    1. Sequential single-token processing over the same sequence.
    2. Multi-token chunked continuation.
    3. Different batch sizes.
    4. Different sequence lengths.
    5. State reset behavior.
    6. Independent sequences with independent states.
    7. Multiple randomized inputs and parameter seeds.

The final concatenated incremental outputs must match the corresponding
full-sequence outputs within a justified numerical tolerance (FP32).

If exact equivalence cannot be established, the incremental implementation
remains UNSUPPORTED and no Mamba-2 decoding speed may be published.

All tests run on CPU, FP32.
"""

from __future__ import annotations

import sys
import time

import torch

sys.path.insert(
    0,
    r"D:\mink_files_updated_repo\benchmarks\praxis_v2_vs_mamba2_retnet\stage2\track_a\incremental_inference",
)
from mamba2_incremental import Mamba2Incremental  # noqa: E402

TOL = 1e-5  # FP32 equivalence tolerance
PRECISION = "float32"
THREADS = torch.get_num_threads()


def _result(recorder, test_name, input_shape, seq_len, result, message, measurements, start):
    return {
        "test_name": test_name,
        "architecture": "Mamba-2",
        "architecture_version": "CPU incremental-state reference",
        "source": "stage2/track_a/incremental_inference/mamba2_incremental.py "
        "(traced to upstream mamba2.py step()/allocate_inference_cache() and "
        "selective_state_update_ref)",
        "source_commit": "e9594ce1c732d97440f0332fdc43170a2294dbfa",
        "configuration": {
            "d_model": 16,
            "d_state": 8,
            "d_conv": 4,
            "expand": 2,
            "headdim": 8,
            "ngroups": 1,
            "chunk_size": 4,
        },
        "input_shape": list(input_shape),
        "sequence_length": seq_len,
        "precision": PRECISION,
        "cpu_threads": THREADS,
        "test_script": "stage2/track_a/incremental_inference/test_equivalence.py",
        "result": result,
        "message": message,
        "measurements": measurements,
        "duration_seconds": time.perf_counter() - start,
    }


def _make_model(seed: int) -> Mamba2Incremental:
    torch.manual_seed(seed)
    return Mamba2Incremental(
        d_model=16, d_state=8, d_conv=4, expand=2, headdim=8, ngroups=1,
    )


def test_full_vs_token_by_token(recorder):
    """Gate 1: full-sequence forward == sequential single-token step()."""
    start = time.perf_counter()
    try:
        B, L, D = 2, 12, 16
        torch.manual_seed(0)
        u = torch.randn(B, L, D)

        model = _make_model(seed=0)
        out_full = model.forward_full(u)  # reference single pass

        conv_state, ssm_state = model.allocate_inference_cache(batch_size=B)
        outs = []
        for t in range(L):
            out_t, conv_state, ssm_state = model.step(u[:, t : t + 1, :], conv_state, ssm_state)
            outs.append(out_t)
        out_inc = torch.cat(outs, dim=1)

        max_abs = (out_full - out_inc).abs().max().item()
        denom = out_inc.abs().max().clamp(min=1e-8)
        rel = (out_full - out_inc).abs().max() / denom
        passed = bool(max_abs < TOL and rel < TOL)

        recorder.append(
            _result(
                recorder,
                "mamba2_incremental_full_vs_token_by_token",
                (B, L, D),
                L,
                "PASS" if passed else "FAIL",
                f"full-sequence vs token-by-token step(): max_abs={max_abs:.3e} rel={rel:.3e} tol={TOL}",
                dict(max_abs=max_abs, rel=rel, tol=TOL, passed=bool(passed)),
                start,
            )
        )
    except Exception as e:  # noqa: BLE001
        recorder.append(
            _result(
                recorder,
                "mamba2_incremental_full_vs_token_by_token",
                (2, 12, 16),
                12,
                "FAIL",
                f"exception: {e!r}",
                {},
                start,
            )
        )


def test_chunked_continuation(recorder):
    """Gate 2: multi-token chunked continuation matches full-sequence."""
    start = time.perf_counter()
    try:
        B, L, D = 2, 12, 16
        torch.manual_seed(1)
        u = torch.randn(B, L, D)

        model = _make_model(seed=1)
        out_full = model.forward_full(u)

        # Process in chunks of 3, carrying state across chunk boundaries.
        conv_state, ssm_state = model.allocate_inference_cache(batch_size=B)
        chunk = 3
        outs = []
        for start_t in range(0, L, chunk):
            end_t = min(start_t + chunk, L)
            out_c, conv_state, ssm_state = model.forward_incremental(
                u[:, start_t:end_t, :], conv_state, ssm_state
            )
            outs.append(out_c)
        out_chunked = torch.cat(outs, dim=1)

        max_abs = (out_full - out_chunked).abs().max().item()
        denom = out_chunked.abs().max().clamp(min=1e-8)
        rel = (out_full - out_chunked).abs().max() / denom
        passed = bool(max_abs < TOL and rel < TOL)

        recorder.append(
            _result(
                recorder,
                "mamba2_incremental_chunked_continuation",
                (B, L, D),
                L,
                "PASS" if passed else "FAIL",
                f"chunked continuation (chunk=3) vs full-sequence: max_abs={max_abs:.3e} rel={rel:.3e} tol={TOL}",
                dict(max_abs=max_abs, rel=rel, tol=TOL, chunk=3, passed=bool(passed)),
                start,
            )
        )
    except Exception as e:  # noqa: BLE001
        recorder.append(
            _result(
                recorder,
                "mamba2_incremental_chunked_continuation",
                (2, 12, 16),
                12,
                "FAIL",
                f"exception: {e!r}",
                {},
                start,
            )
        )


def test_state_reset(recorder):
    """Gate 3: state reset produces a fresh-state result."""
    start = time.perf_counter()
    try:
        B, L, D = 2, 10, 16
        torch.manual_seed(2)
        u = torch.randn(B, L, D)

        model = _make_model(seed=2)
        conv_state, ssm_state = model.allocate_inference_cache(batch_size=B)

        # Process half, reset, process rest; compare to fresh-state second half.
        out_a, conv_state, ssm_state = model.forward_incremental(u[:, : L // 2, :], conv_state, ssm_state)
        model.reset_states(conv_state, ssm_state)
        out_b, conv_state, ssm_state = model.forward_incremental(u[:, L // 2 :, :], conv_state, ssm_state)

        # Fresh-state processing of the second half alone (from zero state).
        conv_state2, ssm_state2 = model.allocate_inference_cache(batch_size=B)
        out_c, _, _ = model.forward_incremental(u[:, L // 2 :, :], conv_state2, ssm_state2)

        # After reset, state should equal fresh-state result.
        max_abs = (out_b - out_c).abs().max().item()
        denom = out_c.abs().max().clamp(min=1e-8)
        rel = (out_b - out_c).abs().max() / denom
        passed = bool(max_abs < TOL and rel < TOL)

        recorder.append(
            _result(
                recorder,
                "mamba2_incremental_state_reset",
                (B, L, D),
                L,
                "PASS" if passed else "FAIL",
                f"state reset equals fresh-state second half: max_abs={max_abs:.3e} rel={rel:.3e} tol={TOL}",
                dict(max_abs=max_abs, rel=rel, tol=TOL, passed=bool(passed)),
                start,
            )
        )
    except Exception as e:  # noqa: BLE001
        recorder.append(
            _result(
                recorder,
                "mamba2_incremental_state_reset",
                (2, 10, 16),
                10,
                "FAIL",
                f"exception: {e!r}",
                {},
                start,
            )
        )


def test_independent_sequences(recorder):
    """Gate 4: independent sequences with independent states do not interfere."""
    start = time.perf_counter()
    try:
        B, L, D = 2, 10, 16
        torch.manual_seed(3)
        u = torch.randn(B, L, D)

        model = _make_model(seed=3)
        # Process both sequences together.
        conv_state, ssm_state = model.allocate_inference_cache(batch_size=B)
        out_joint, _, _ = model.forward_incremental(u, conv_state, ssm_state)

        # Process each sequence independently with its own state.
        outs = []
        for b in range(B):
            conv_s, ssm_s = model.allocate_inference_cache(batch_size=1)
            out_b, _, _ = model.forward_incremental(u[b : b + 1, :, :], conv_s, ssm_s)
            outs.append(out_b)
        out_indep = torch.cat(outs, dim=0)

        max_abs = (out_joint - out_indep).abs().max().item()
        denom = out_indep.abs().max().clamp(min=1e-8)
        rel = (out_joint - out_indep).abs().max() / denom
        passed = bool(max_abs < TOL and rel < TOL)

        recorder.append(
            _result(
                recorder,
                "mamba2_independent_sequences",
                (B, L, D),
                L,
                "PASS" if passed else "FAIL",
                f"joint batch vs independent per-sequence states: max_abs={max_abs:.3e} rel={rel:.3e} tol={TOL}",
                dict(max_abs=max_abs, rel=rel, tol=TOL, passed=bool(passed)),
                start,
            )
        )
    except Exception as e:  # noqa: BLE001
        recorder.append(
            _result(
                recorder,
                "mamba2_independent_sequences",
                (2, 10, 16),
                10,
                "FAIL",
                f"exception: {e!r}",
                {},
                start,
            )
        )


def test_multiple_lengths_and_seeds(recorder):
    """Gate 5: equivalence holds across lengths and random seeds."""
    start = time.perf_counter()
    try:
        results = []
        for seed in range(3):
            torch.manual_seed(seed)
            model = _make_model(seed=seed)
            for L in [5, 8, 13]:
                B, D = 1, 16
                u = torch.randn(B, L, D)
                out_full = model.forward_full(u)
                conv_state, ssm_state = model.allocate_inference_cache(batch_size=B)
                outs = []
                for t in range(L):
                    out_t, conv_state, ssm_state = model.step(
                        u[:, t : t + 1, :], conv_state, ssm_state
                    )
                    outs.append(out_t)
                out_inc = torch.cat(outs, dim=1)
                max_abs = (out_full - out_inc).abs().max().item()
                denom = out_inc.abs().max().clamp(min=1e-8)
                rel = (out_full - out_inc).abs().max() / denom
                results.append((seed, L, max_abs, rel, bool(max_abs < TOL and rel < TOL)))

        all_pass = all(r[4] for r in results)
        worst = max(r[2] for r in results)
        worst_rel = max(r[3] for r in results)

        recorder.append(
            _result(
                recorder,
                "mamba2_incremental_lengths_and_seeds",
                (1, 13, 16),
                13,
                "PASS" if all_pass else "FAIL",
                f"{len(results)} (seed, length) cases; worst max_abs={worst:.3e} worst_rel={worst_rel:.3e} tol={TOL}",
                dict(cases=results, worst_max_abs=worst, worst_rel=worst_rel, tol=TOL, all_pass=bool(all_pass)),
                start,
            )
        )
    except Exception as e:  # noqa: BLE001
        recorder.append(
            _result(
                recorder,
                "mamba2_incremental_lengths_and_seeds",
                (1, 13, 16),
                13,
                "FAIL",
                f"exception: {e!r}",
                {},
                start,
            )
        )


def run_all():
    recorder = []
    test_full_vs_token_by_token(recorder)
    test_chunked_continuation(recorder)
    test_state_reset(recorder)
    test_independent_sequences(recorder)
    test_multiple_lengths_and_seeds(recorder)

    passed = sum(1 for r in recorder if r["result"] == "PASS")
    failed = sum(1 for r in recorder if r["result"] == "FAIL")
    print("=" * 60)
    print("MAMBA-2 INCREMENTAL-STATE EQUIVALENCE GATE")
    print("=" * 60)
    print(f"Total : {len(recorder)}")
    print(f"PASS  : {passed}")
    print(f"FAIL  : {failed}")
    for r in recorder:
        print(f"  - {r['test_name']}: {r['result']}  {r['message']}")
    print("=" * 60)
    gate_passed = failed == 0
    print(f"GATE (no decoding claims without this): {'PASSED' if gate_passed else 'FAILED'}")
    return recorder, gate_passed


if __name__ == "__main__":
    run_all()
