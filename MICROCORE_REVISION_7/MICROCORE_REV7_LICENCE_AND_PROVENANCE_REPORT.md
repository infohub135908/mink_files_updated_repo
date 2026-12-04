# MICROCORE Revision 7 — Licence and Provenance Report

**Audit Date:** 2026-11-17  
**Standard:** §6.3 Strict Licence Eligibility + §13 Source Verification  
**Scope:** All 58 sources audited (10 selected, 48 rejected/unverified)

---

## Licence Allowlist Compliance (§6.3)

| Licence | Status | Sources |
|---|---|---|
| Apache-2.0 | ✅ ALLOWED | Code-Feedback, NuminaMath-CoT, OpenHands-SFT, Magicoder-OSS (MIT), SWE-Gym (MIT) |
| MIT | ✅ ALLOWED | SWE-Gym, OpenHands-SFT, Magicoder-OSS |
| CC-BY-4.0 | ✅ ALLOWED | HelpSteer2, Nemotron-Pivot |
| ODC-By | ✅ ALLOWED | FineWeb-Edu, OpenWebMath |
| Apache-2.0 / MIT / CC-BY-4.0 / ODC-By | **All selected sources compliant** | 10/10 |

### Excluded Licences (§6.3 Auto-Reject)

| Licence | Reason | Sources Affected |
|---|---|---|
| CC-BY-SA-3.0 | Share-alike; no legal review | Wikipedia 20231101.en |
| CC-BY-SA-4.0 | Share-alike; no legal review | stack-exchange-preferences |
| CC-BY-NC-4.0 | Non-commercial | no_robots |
| Research-only / NC | Non-commercial | oi-uae/cyber-security |
| FLAN derivation | Legal review required | SlimOrca, OpenOrca |
| GPT-4 output provenance | OpenAI terms may restrict | UltraFeedback, orca-agentinstruct |
| SUBSET-LEVEL (unverified) | Per-subset verification debt | Dolmino, Tulu-3, SmolTalk, Proof-Pile-2 |
| LICENCE_UNKNOWN / NOASSERTION | Cannot evaluate | OpenHermes-2.5, stackv2_edu_filtered |
| Mixed (per-source) | Legal review required | Proof-Pile-2 |

---

## Selected Sources — Licence Evidence

| Source | Licence | Scope | Verification Method | Evidence URL | Date Verified |
|---|---|---|---|---|---|
| FineWeb-Edu | ODC-By | DATASET-WIDE | HF API licence tag | https://huggingface.co/api/datasets/HuggingFaceFW/fineweb-edu | 2026-11-15 |
| OpenWebMath | ODC-By | DATASET-WIDE | HF API licence tag | https://huggingface.co/api/datasets/open-web-math/open-web-math | 2026-11-15 |
| SWE-Gym | MIT | DATASET-WIDE | HF API licence tag | https://huggingface.co/api/datasets/SWE-Gym/SWE-Gym | 2026-11-16 |
| OpenHands-SFT | MIT | DATASET-WIDE | HF API licence tag | https://huggingface.co/api/datasets/SWE-Gym/OpenHands-SFT-Trajectories | 2026-11-16 |
| Code-Feedback | Apache-2.0 | DATASET-WIDE | HF API licence tag | https://huggingface.co/api/datasets/m-a-p/Code-Feedback | 2026-11-16 |
| Nemotron-Pivot | CC-BY-4.0 | DATASET-WIDE | HF API licence tag + Card | https://huggingface.co/api/datasets/nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1 | 2026-11-16 |
| Magicoder-OSS | MIT | DATASET-WIDE | HF API licence tag | https://huggingface.co/api/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K | 2026-11-16 |
| NuminaMath-CoT | Apache-2.0 | DATASET-WIDE | HF API licence tag | https://huggingface.co/api/datasets/project-numina/NuminaMath-CoT | 2026-11-16 |
| HelpSteer2 | CC-BY-4.0 | DATASET-WIDE | HF API licence tag | https://huggingface.co/api/datasets/nvidia/HelpSteer2 | 2026-11-16 |
| oasst1 | Apache-2.0 | DATASET-WIDE | HF API licence tag | https://huggingface.co/api/datasets/OpenAssistant/oasst1 | 2026-11-16 |

**All 10 selected sources: dataset-wide licence, verified via HF API, ungated.**

---

## Provenance Chain

### FineWeb-Edu (REV7-PT-001)
- **Upstream:** Common Crawl (CC-BY-SA 4.0 for crawl metadata; content retains original licences)
- **Pipeline:** FineWeb deduplication → Educational filtering (FastText classifier) → FineWeb-Edu
- **Licence transformation:** ODC-By applied to filtered dataset (covers compilation rights)
- **File-level:** Not applicable (dataset-wide)
- **Attribution:** Common Crawl + FineWeb pipeline

### OpenWebMath (REV7-PT-002)
- **Upstream:** Common Crawl → Math-specific extraction (heuristic + classifier)
- **Pipeline:** Document extraction → Math content classification → String deduplication
- **Licence transformation:** ODC-By applied to compilation
- **File-level:** Not applicable
- **Attribution:** open-web-math project (Keiran Paster et al.)

### SWE-Gym (REV7-AG-001)
- **Upstream:** 11 public GitHub repos (permissive licences verified per repo)
- **Pipeline:** Docker environment creation → Test suite execution → Gold patch collection
- **Licence:** MIT (dataset-wide compilation)
- **File-level:** Each repo retains original licence (verified permissive)
- **Attribution:** SWE-Gym team (Pan et al.)

### OpenHands-SFT (REV7-AG-002)
- **Upstream:** SWE-Gym environments + OpenHands agent rollouts
- **Pipeline:** Agent execution → Success filtering (train.success.oss split)
- **Licence:** MIT (dataset-wide)
- **File-level:** Inherits SWE-Gym repo licences
- **Attribution:** SWE-Gym team

### Code-Feedback (REV7-AG-003)
- **Upstream:** Public GitHub Python repos (permissive) + Model-generated fixes
- **Pipeline:** Code execution → Runtime error capture → Iterative fix generation
- **Licence:** Apache-2.0 (dataset-wide)
- **File-level:** Original code retains repo licence; generated fixes under Apache-2.0
- **Attribution:** m-a-p (Model Agents Project)

### Nemotron-Pivot (REV7-AG-004)
- **Upstream:** Terminal-Bench-style ATCB tasks (630 tasks) + GLM-5.1 teacher + Terminus-2 agent
- **Pipeline:** Teacher generates actions → Verifier validates → Verifier-passed only retained
- **Licence:** CC-BY-4.0 (dataset-wide); card confirms commercial use OK
- **File-level:** Fictional scenario data; no real PII per card
- **Attribution:** NVIDIA (Nemotron-Terminal paper arXiv:2602.21193)

### Magicoder-OSS (REV7-PO-001)
- **Upstream:** Public GitHub repos (permissive licences) → Code snippet extraction
- **Pipeline:** OSS seed selection → GPT-3.5-Turbo instruction generation → Filtering
- **Licence:** MIT (dataset-wide); seeds from permissive repos
- **File-level:** Seeds traceable to original repos
- **Attribution:** UIUC (Magicoder paper arXiv:2312.02120)

### NuminaMath-CoT (REV7-PO-002)
- **Upstream:** Competition problems (GSM8K, MATH, AMC, AIME, etc.) — public domain / competition terms
- **Pipeline:** Problem curation → CoT generation/verification → Deduplication
- **Licence:** Apache-2.0 (dataset-wide)
- **File-level:** Problems from public competitions; solutions generated
- **Attribution:** Project Numina

### HelpSteer2 (REV7-PO-003)
- **Upstream:** Human-written prompts + Human annotator preferences
- **Pipeline:** Prompt collection → Response generation → Human annotation (helpfulness)
- **Licence:** CC-BY-4.0 (dataset-wide)
- **File-level:** Human data; NVIDIA-documented collection
- **Attribution:** NVIDIA (HelpSteer2 paper arXiv:2311.09527)

### oasst1 (REV7-PO-004)
- **Upstream:** Human-written conversation trees (OpenAssistant crowdsourcing)
- **Pipeline:** Crowdsourced chat → Moderation → Tree structure
- **Licence:** Apache-2.0 (dataset-wide)
- **File-level:** Human data; moderated
- **Attribution:** OpenAssistant (LAION)

---

## Rejected Sources — Licence Failure Details

### Wikipedia 20231101.en (REV6-PT-010)
- **Licence:** CC-BY-SA-3.0 (GFDL dual)
- **Failure:** Share-alike (SA) clause requires derivative works under same licence
- **Legal review:** None documented
- **§6.3 verdict:** Auto-reject (share-alike excluded without documented legal review)
- **Impact:** 0.15B pretrain tokens excluded

### stack-exchange-preferences (REV6-PT-017)
- **Licence:** CC-BY-SA-4.0
- **Failure:** Share-alike (SA) clause requires derivative works under same licence
- **Legal review:** None documented
- **Additional issues:** 44% non-SO prose; unreliable classifier precision; thin language coverage
- **§6.3 verdict:** Auto-reject (share-alike excluded without documented legal review)
- **Impact:** 1.25B pretrain tokens excluded (47.5% of Rev 6 pretrain budget)

### The Stack v2 (REV6-PT-006)
- **Licence:** Apache-2.0 (code files) + Software Heritage/Inria bulk agreement
- **Failure:** Gated access (auto-accept gate + SWH agreement required)
- **Licence status:** CONDITIONAL — code files permissive but bulk access restricted
- **§6.1 verdict:** Auto-reject (gated access)
- **Impact:** 8B+ multilingual code tokens blocked

### stackv2_edu_filtered (REV6-PT-007)
- **Licence:** LICENCE_UNCLEAR (no tag on dataset card)
- **Failure:** Cannot verify licence eligibility
- **§6.3 verdict:** Auto-reject (licence unclear)
- **Impact:** 2.5B educational code tokens blocked

---

## Licence Obligations for Selected Corpus

| Obligation | Sources | Compliance Plan |
|---|---|---|
| Attribution (CC-BY-4.0 / ODC-By) | FineWeb-Edu, OpenWebMath, HelpSteer2, Nemotron-Pivot | Maintain attribution manifest; include in model card |
| Attribution + Licence copy (MIT / Apache-2.0) | SWE-Gym, OpenHands-SFT, Code-Feedback, Magicoder-OSS, NuminaMath-CoT, oasst1 | Include licence texts in distribution; model card attribution |
| Commercial use | All selected | All permit commercial use (ODC-By, MIT, Apache-2.0, CC-BY-4.0) |
| Derivative works | All selected | All permit derivative works (model training = derivative) |
| Share-alike | **None** | No share-alike sources in compliant selection |

---

## Provenance Gaps (Selected Sources)

| Source | Gap | Risk | Mitigation |
|---|---|---|---|
| FineWeb-Edu | Upstream Common Crawl content licences unknown per page | Some pages may have restrictive terms | ODC-By covers compilation; document assumption |
| OpenWebMath | Same as FineWeb-Edu | Same | Same |
| Code-Feedback | Model-generated fixes (GPT-3.5-Turbo?) — provenance unclear | OpenAI output terms may apply to generated portions | Apache-2.0 on dataset; document generation method |
| Nemotron-Pivot | Teacher model GLM-5.1 (Z.ai) — output terms unknown | Z.ai terms may restrict commercial use of outputs | Card states commercial use OK; verify Z.ai terms |
| Magicoder-OSS | GPT-3.5-Turbo instruction generation | OpenAI output terms may restrict | MIT on dataset; seeds from permissive repos only |

---

## Recommendations

1. **Document legal review for CC-BY-SA** if Wikipedia/Stack Exchange ever reconsidered (currently excluded)
2. **Verify Z.ai GLM-5.1 output terms** for Nemotron-Pivot teacher actions
3. **Verify OpenAI GPT-3.5-Turbo output terms** for Code-Feedback generated fixes and Magicoder-OSS instructions
4. **Build attribution manifest** for all 10 selected sources (automated from this report)
5. **Monitor licence changes** on HF dataset cards (set up periodic re-check)

---

*End of Licence and Provenance Report*