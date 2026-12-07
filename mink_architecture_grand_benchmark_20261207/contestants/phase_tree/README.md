# MINK AI — Total Architecture Redesign & Token-Budget Research (`2026-12-07`)

**Isolated Research Workspace:** `D:\mink_research\mink_prism_total_redesign_20261207\`  
**Selected Architecture:** **MINK-PRAXIS (PRISM-2)** — Predictive-Residual Associative & Cross-Layer Anchor Architecture  
**Verdict:** `READY FOR GPU SMOKE TEST` (CPU validation complete; MI300X hardware validation pending)

## Directory Layout
- `research/` — First-principles reassessment (`problem_definition.md`, `prior_art_review.md`), 5-candidate comparison (`candidate_architectures.md`, `architecture_decisions.md`), full math & complexity specs (`mathematical_design.md`, `complexity_analysis.md`), 30B compute plan (`30b_training_analysis.md`), and token-budget debate (`token_budget_research_and_debate.md`).
- `src/` — Independent executable implementation (`operations/kram_ops.py`, `memory/praxis_blocks.py`, `model/config.py`, `model/praxis_model.py`, `training/trainer.py`, `utilities/tokenizer_adapter.py`, `utilities/profiling.py`) + read-only baseline copies (`baseline/`).
- `configs/` — `praxis_313m.json` (`313,248,660` params), `praxis_41m_pilot.json` (`41,083,906` params), `praxis_tiny_cpu.json` (`37,752` params).
- `tests/` — 28 automated pytest checks across `unit/`, `causality/`, `memory/`, `retrieval/`, `numerical/`, `learning/`, and `regression/`.
- `benchmarks/` & `experiments/` — Multi-seed GQA comparison CSVs, CPU scaling/RSS profile, 60-run ablation CSV, Phase II screening, and token-budget scaling/repetition/curriculum CSVs.
- `audits/` & `reports/` — Full test inventory, failure log, implementation audit, final audit, and synthesis reports (`architecture_report.md`, `benchmark_report.md`, `ablation_report.md`, `final_verdict.md`).

## Quick Reproduction (CPU)
```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
python -m pytest -v D:\mink_research\mink_prism_total_redesign_20261207\tests
python -u -B D:\mink_research\mink_prism_total_redesign_20261207\scripts\run_memory_profile.py
python -u -B D:\mink_research\mink_prism_total_redesign_20261207\scripts\run_gqa_comparison.py
python -u -B D:\mink_research\mink_prism_total_redesign_20261207\scripts\run_ablations.py
python -u -B D:\mink_research\mink_prism_total_redesign_20261207\scripts\run_token_budget_experiments.py
```
