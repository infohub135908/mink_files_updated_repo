# Baseline inventory

Recorded before continuation edits on 2026-11-29.

- Working directory: `D:\code\mink`.
- Git branch: `main`; baseline commit: `6525212adec0b445d98de0cc8d6225515e35ae61`.
- Remote: `origin https://github.com/infohub135908/mink_files.git` (fetch/push).
- Pre-existing untracked directories were preserved: `mink_architecture_redesign/`, `mink_cpr_audit/`, `mink_final_validation/`, `mink_hybrid_validation/`.
- Repository-tracked files are reports only; the executable validation code was already untracked user work.

## Existing executable evidence

- `mink_final_validation/src/gqa_model.py`: current GQA control.
- `mink_final_validation/src/retrieval_tasks.py`: synthetic retrieval generators.
- `mink_final_validation/src/train_eval.py`: synthetic runner.
- `mink_final_validation/tests/test_gqa.py` and `test_retrieval_tasks.py`: pre-existing CPU tests.
- `mink_hybrid_validation/src/upstream_fla_preflight.py`: pre-existing fail-closed FLA check.

## Duplicate/conflicting implementations

`mink_cpr_audit/model.py` contains archived CPR and a small transformer baseline; `mink_architecture_redesign/src/models.py` contains a separate tiny research model with a homemade `GatedDeltaMemory`; `mink_final_validation/src/gqa_model.py` is the production-faithful GQA control. These are not interchangeable. The continuation modifies only the GQA validation path and does not promote or reuse the research recurrence as KDA/GDN.

The CPR, redesign, final validation, and hybrid reports were not overwritten. No commit, push, or history rewrite occurred.
