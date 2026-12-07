"""Build tokenizer/model contract documentation for Correction Release V2.

Reads the original contract/benchmark evidence and emits a versioned, corrected
report. No tokenizer is trained, no vocabulary is frozen, and the model
architecture is not modified.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

W = r"D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206"
V2 = os.path.join(W, "CORRECTION_RELEASE_V2")
OUT = os.path.join(V2, "tokenizer")
MC = os.path.join(W, "model_integration", "MODEL_TOKENIZER_CONTRACT_REPORT.json")
CFG = os.path.join(W, "model_integration", "MODEL_CONFIG_CANDIDATE.json")
BENCH = os.path.join(W, "tokenizer_candidates", "TOKENIZER_BENCHMARK_REPORT.json")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    mc = json.load(open(MC, encoding="utf-8"))
    cfg = json.load(open(CFG, encoding="utf-8"))
    bench = json.load(open(BENCH, encoding="utf-8"))
    model = mc["model_contract"]
    config313 = cfg["config_313m"]
    config41 = cfg["config_41m_pilot"]

    # Embedding cost for tied embeddings: vocab * d_model.
    embedding_costs = []
    for v in (8192, 16384, 24576, 32768, 48000):
        embedding_costs.append({
            "vocab_size": v,
            "d_model_313m": config313["d_model"],
            "tied_embedding_params_313m": v * config313["d_model"],
            "delta_vs_48000_313m": (v - 48000) * config313["d_model"],
            "d_model_41m": config41["d_model"],
            "tied_embedding_params_41m": v * config41["d_model"],
        })

    # Preserve historical B.3 points exactly, clearly labelled.
    historical = []
    for c in bench["candidates"]:
        if c["status"] == "MEASURED_REAL_CORPUS_B3":
            historical.append({
                "algorithm": c["algorithm"],
                "vocab_size": c["vocab_size"],
                "corpus_bytes": c["source_bytes"],
                "bytes_per_token": c["bytes_per_token"],
                "tokens_per_byte": c["tokens_per_byte"],
                "heldout_gap_pct": c["heldout_gap_pct"],
                "status": "HISTORICAL_SAMPLE_RESULT_NOT_PRODUCTION",
            })

    candidates = []
    for algo in ("byte_bpe", "byte_unigram"):
        for v in (8192, 16384, 24576, 32768, 48000):
            candidates.append({
                "candidate_id": f"mink_{algo}_v{v}",
                "algorithm": f"mink_{algo}",
                "vocab_size": v,
                "status": "NOT_RUN_ELIGIBLE_CORPUS_ABSENT",
                "eligible_for_production": False,
            })

    plan = {
        "schema": "mink_tokenizer_experiment_plan/2",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "approval_gate": "A-08",
        "status": "PLAN_READY_NOT_EXECUTED",
        "prerequisites": [
            "A-01..A-07 approved by the responsible humans",
            "non-empty final eligible corpus with verified licence/privacy/benchmark clearance",
            "frozen training/holdout split manifest with source and record hashes",
            "no unapproved data used for training or holdout",
        ],
        "algorithms": ["mink_byte_bpe", "mink_byte_unigram"],
        "vocab_sizes": [8192, 16384, 24576, 32768, 48000],
        "candidates": candidates,
        "identical_experiment_data": {
            "training_corpus": "SAME_APPROVED_CORPUS_FOR_EVERY_CANDIDATE",
            "holdout_corpus": "SAME_APPROVED_HOLDOUT_FOR_EVERY_CANDIDATE",
            "split_policy": "PROJECT_LEVEL_LEAVE_ONE_OUT_WITH_HASH_MANIFEST",
            "record_level_overlap_forbidden": True,
            "evaluation_reservation_union_excluded_from_training": True,
        },
        "evaluation_dimensions": [
            "bytes_per_token",
            "tokens_per_byte",
            "vocabulary_utilization",
            "heldout_compression_gap",
            "code_domain_coverage",
            "terminal_and_os_command_coverage",
            "cybersecurity_coverage",
            "software_engineering_coverage",
            "computational_science_coverage",
            "mathematical_notation_coverage",
            "technical_english_coverage",
            "encoder_throughput_bytes_per_second",
            "peak_memory",
            "training_time",
            "model_embedding_parameter_cost",
        ],
        "embedding_parameter_cost": embedding_costs,
        "decision_policy": {
            "must_not_preselect_48k": True,
            "requires_tokenizer_lead_and_model_owner": True,
            "production_tokenizer_must_match_model_vocab": True,
            "no_external_tokenizer_artifacts": True,
            "note": "48,000 is the current model configuration, not a justified tokenizer choice.",
        },
        "reproducibility": {
            "record_every_artifact_sha256": True,
            "record_source_manifest_sha256": True,
            "record_split_manifest_sha256": True,
            "record_runtime_and_hardware": True,
        },
        "prohibited_until_approval": [
            "training any candidate on unapproved data",
            "freezing or publishing a production vocabulary",
            "claiming synthetic v512 results are production validation",
            "using GPT-Nano or unrelated pretrained tokenizer artifacts",
        ],
    }

    contract = {
        "schema": "mink_tokenizer_model_contract/2",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "TECHNICALLY_VERIFIED_TOKENIZER_ABSENT",
        "model": {
            "vocab_size": model["model_vocab_size"],
            "params_313m": model["model_params_313m"],
            "actual_params_313m": model["actual_params_313m"],
            "params_match_313m": model["params_match_313m"],
            "params_41m": model["model_params_41m"],
            "actual_params_41m": model["actual_params_41m"],
            "params_match_41m": model["params_match_41m"],
            "tied_embeddings": model["tied_embeddings"],
            "special_tokens": model["special_token_contract"],
            "architecture_modified": False,
        },
        "synthetic_validation": {
            "artifact": mc["tokenizer_correctness"]["artifact_tested"],
            "artifact_sha256": mc["tokenizer_correctness"]["artifact_sha256"],
            "vocab_size": 512,
            "contract_checks_passed": mc["tokenizer_correctness"]["contract_checks_passed"],
            "contract_checks_total": mc["tokenizer_correctness"]["contract_checks_total"],
            "loss_equivalence": mc["integration_test"]["loss_equivalence"],
            "gradient_equivalence": mc["integration_test"]["grad_equivalence"],
            "tied_embedding_preserved": mc["integration_test"]["tied_embedding_preserved"],
            "scope": "SYNTHETIC_V512_INTEGRATION_TEST_ONLY",
        },
        "production_tokenizer": {
            "exists": False,
            "algorithm": None,
            "vocab_size": None,
            "sha256": None,
            "vocab_matches_model": False,
            "blocker": "No production tokenizer trained on an approved eligible corpus.",
        },
        "historical_research": {
            "results": historical,
            "scope": "HISTORICAL_B3_SAMPLE_NOT_CURRENT_PRODUCTION_MEASUREMENT",
            "byte_unigram_status": "NOT_ADEQUATELY_TESTED_ON_THE_SAME_APPROVED_CORPUS",
            "comparison_caveat": "Byte-Unigram synthetic throughput is not comparable to real-corpus BPE compression.",
        },
        "candidate_framework": {
            "path": "CORRECTION_RELEASE_V2/tokenizer/TOKENIZER_EXPERIMENT_PLAN.json",
            "status": "PLAN_READY_NOT_EXECUTED",
            "eligible_corpus_records": 0,
            "eligible_corpus_bytes": 0,
        },
        "token_accounting": {
            "mink_tokens": None,
            "status": "NOT_MEASURED",
            "reason": "No final eligible corpus and no production tokenizer.",
        },
        "approval_gate": "A-08",
        "responsible": ["TOKENIZER_LEAD", "MODEL_OWNER"],
    }

    plan_path = os.path.join(OUT, "TOKENIZER_EXPERIMENT_PLAN.json")
    contract_path = os.path.join(OUT, "TOKENIZER_MODEL_CONTRACT_REPORT.json")
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)
        f.write("\n")
    with open(contract_path, "w", encoding="utf-8") as f:
        json.dump(contract, f, indent=2)
        f.write("\n")

    md = f"""# MINK Tokenizer Status Report (Correction Release V2)

Generated: `{contract['generated_utc']}`  
Approval gate: **A-08 — PENDING**

## Current status

- **Production tokenizer: NONE.** No tokenizer trained on an approved eligible corpus exists.
- **Production vocabulary: NONE.** The model vocabulary is 48,000; it is not a tokenizer choice.
- **MINK training tokens: `NOT_MEASURED`.** No eligible corpus and no production tokenizer.
- Model architecture: **unchanged**.

## Model contract (verified)

| Check | Value |
|---|---|
| Model vocabulary | 48,000 |
| 313M parameters | 313,467,904 (actual 313,467,904) |
| 41M pilot parameters | 41,103,872 (actual 41,103,872) |
| Tied embeddings | true |
| Special IDs | PAD=0, BOS=1, EOS=2, bytes 3..258 |
| Production tokenizer exists | false |

The **34/34** contract checks and the loss/gradient equivalence tests were run on
the **synthetic vocabulary-512 artifact** `byte_bpe_synthetic_v512.json`
(SHA-256 `12ac4feb...`). They validate the integration harness; they do **not**
validate a production tokenizer.

## Historical research (not production measurements)

| Algorithm | Vocab | Sample bytes | Bytes/token | Status |
|---|---:|---:|---:|---|
{chr(10).join(f"| {h['algorithm']} | {h['vocab_size']:,} | {h['corpus_bytes']:,} | {h['bytes_per_token']} | historical B.3 sample |" for h in historical)}

The B.3 sample is 403,607 bytes. These points are historical sample results, not
current production-corpus measurements. Byte-Unigram was not adequately tested on
the same approved real corpus; its synthetic throughput cannot be compared with
real-corpus BPE compression.

## Candidate experiment plan

- Algorithms: MINK byte-BPE and MINK byte-Unigram.
- Vocabulary sizes: 8,192; 16,384; 24,576; 32,768; 48,000.
- All candidates must use **identical** approved training and holdout data with
  hash-manifested project-level splits.
- Evaluation covers compression, vocabulary utilization, held-out gap, domain
  coverage (code, terminal/OS, cybersecurity, software engineering, computational
  science, mathematics, technical English), throughput, memory, training time,
  and tied-embedding parameter cost.
- Current status: **PLAN_READY_NOT_EXECUTED** — zero eligible records, zero bytes.

Tied-embedding cost at 48,000 × 1,024 = 49,152,000 parameters for the 313M config.
Smaller vocabularies reduce this cost; the plan records the exact deltas rather
than presuming 48K.

## Prohibited until A-08

Training a candidate on unapproved data, freezing/publishing a production
vocabulary, claiming synthetic v512 results as production validation, or using
GPT-Nano/unrelated pretrained tokenizer artifacts.
"""
    with open(os.path.join(OUT, "TOKENIZER_STATUS_REPORT.md"), "w", encoding="utf-8") as f:
        f.write(md)

    print(json.dumps({
        "production_tokenizer_exists": False,
        "model_vocab": 48000,
        "params_313m": model["actual_params_313m"],
        "params_41m": model["actual_params_41m"],
        "synthetic_checks": f"{mc['tokenizer_correctness']['contract_checks_passed']}/{mc['tokenizer_correctness']['contract_checks_total']}",
        "candidates": len(candidates),
        "plan": plan_path,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
