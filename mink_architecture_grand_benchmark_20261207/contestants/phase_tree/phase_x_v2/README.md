# MINK PRAXIS Phase X V2 — isolated repair candidate

This directory was created because `phase_x/` already contained work. It does not modify `D:\code\mink`, frozen `phase_ix/`, or their historical results.

## Scope completed in this increment

- Recorded the production baseline (`08cdc8cf8cac2abfa5057f8a59a142bfd5572cbc`) and its pre-existing dirty state, plus hashes for the audited Python inputs.
- Re-audited the frozen V2 recurrence and streaming path.
- Implemented a narrow V3 candidate in `src/praxis_v3.py`:
  1. `v_anchor0` is now explicitly intra-forward rather than cross-chunk state.
  2. the KRAM read gate receives retrieved-vector energy as well as pre-read features.
- Added V3 causality, irregular multi-macro-block streaming, and finite/bounded-gate tests.
- Re-ran the frozen Phase IX engineering suite.

## Results and limits

`pytest tests/test_praxis_v3.py`: **3 passed**.  Frozen Phase IX suite: **16 passed**.

This is engineering validation only. No claimed distractor, long-association, multi-hop, language-model, throughput, or GPU improvement has been measured in this increment. The architecture status is therefore **RESEARCH_CANDIDATE_ONLY**.

Run `python -B scripts/verify_integrity.py` from this directory to refresh the source/environment/prod-state records. Run V3 tests with `python -m pytest -q tests/test_praxis_v3.py`.
