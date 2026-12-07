# MINK-PRAXIS Phase IX — Intelligence Preservation & Scaling Challenge

Isolated Phase IX workspace under [`D:\mink_research\mink_prism_total_redesign_20261207\phase_ix\`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/).  
Frozen Phase VIII files (`src/`, `configs/`, `tests/`, `benchmarks/`, `experiments/`, `audits/`, `reports/`) and [`D:\code\mink`](file:///D:/code/mink/) were **never modified**.

---

## Directory Layout

- **`src/`**
  - [`praxis_v2.py`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/src/praxis_v2.py): `PRAXISV2Model` & `PRAXISV2Config` (`Anchor-KV -> Anchor-SharedKV -> KRAM -> KRAM`, per-head KRAM `o_norm`, `out_gate`, `res_scale=0.25`, configurable flags for controlled ablations)
  - [`csv_utils.py`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/src/csv_utils.py): Incremental row-by-row CSV writer for interruption-safe runs
- **`configs/`**
  - [`praxis_v2_tiny_cpu.json`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/configs/praxis_v2_tiny_cpu.json) (`37,712` params)
  - [`praxis_v2_41m_pilot.json`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/configs/praxis_v2_41m_pilot.json) (`41,102,626` params)
  - [`praxis_v2_313m.json`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/configs/praxis_v2_313m.json) (`313,458,516` params)
- **`scripts/`**: Standalone single-responsibility experiment runners (`phase9a_*`, `phase9b_*`, `phase9c_*`, `phase9d_*`, `phase9e_*`, `phase9f_*`, `phase9i_*`, `phase9kl_*`, `praxis_amd_smoke_test.py`)
- **`tests/`**: [`test_phase_ix_comprehensive.py`](file:///D:/mink_research/mink_prism_total_redesign_20261207/phase_ix/tests/test_phase_ix_comprehensive.py) (`16` automated Phase IX checks complementing `28` frozen Phase VIII tests)
- **`experiments/results/` & `experiments/logs/`**: Raw CSVs, corpus provenance JSON, and full pytest/runner logs
- **`reports/` & `audits/`**: Component audits, benchmark reports, scaling projections, regression & failure logs, and final verdict

---

## Reproduction Commands (CPU-Only Environment)

Always set `PYTHONDONTWRITEBYTECODE=1` / `-B` so `D:\code\mink` remains byte-for-byte untouched:

```powershell
$env:PYTHONDONTWRITEBYTECODE="1"

# 1. Full automated regression + Phase IX test suite (44 tests)
pytest -p no:cacheprovider -v D:\mink_research\mink_prism_total_redesign_20261207\tests D:\mink_research\mink_prism_total_redesign_20261207\phase_ix\tests

# 2. Phase IX-A: Distractor failure diagnosis & controlled fix suite
python -B D:\mink_research\mink_prism_total_redesign_20261207\phase_ix\scripts\phase9a_diagnose_distractor.py
python -B D:\mink_research\mink_prism_total_redesign_20261207\phase_ix\scripts\phase9a_test_fixes.py

# 3. Phase IX-B / IX-C: Long-distance & compositional reasoning
python -B D:\mink_research\mink_prism_total_redesign_20261207\phase_ix\scripts\phase9b_long_distance.py
python -B D:\mink_research\mink_prism_total_redesign_20261207\phase_ix\scripts\phase9c_associative_reasoning.py

# 4. Phase IX-D / IX-E / IX-K / IX-L: MINK-tokenized LM, scaling, budget & curriculum
python -B D:\mink_research\mink_prism_total_redesign_20261207\phase_ix\scripts\phase9d_language_modeling.py
python -B D:\mink_research\mink_prism_total_redesign_20261207\phase_ix\scripts\phase9e_scale_and_313m.py
python -B D:\mink_research\mink_prism_total_redesign_20261207\phase_ix\scripts\phase9kl_budget_curriculum.py

# 5. Phase IX-F / IX-G / IX-H / IX-J & IX-I / IX-M: Deep audits & ablations
python -B D:\mink_research\mink_prism_total_redesign_20261207\phase_ix\scripts\phase9f_deep_audits.py
python -B D:\mink_research\mink_prism_total_redesign_20261207\phase_ix\scripts\phase9i_ablations_and_generalization.py

# 6. AMD ROCm/HIP Smoke Test (fails closed on CPU; target for MI300X bring-up)
python -B D:\mink_research\mink_prism_total_redesign_20261207\phase_ix\scripts\praxis_amd_smoke_test.py --variant praxis_v2
```
