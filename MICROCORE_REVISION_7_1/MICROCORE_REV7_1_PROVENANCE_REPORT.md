# MICROCORE Revision 7.1 — Provenance Report

**Audit Date:** 2026-11-17  
**Standard:** §13 Source Verification and Evidence Requirements

---

## Selected Sources — Provenance Chains

| Source | Upstream | Pipeline | Licence | File-Level | Attribution |
|---|---|---|---|---|---|
| FineWeb-Edu | Common Crawl | FineWeb dedup → Educational filter | ODC-By (compilation) | N/A (dataset-wide) | Common Crawl + FineWeb |
| OpenWebMath | Common Crawl | Math extraction → String dedup | ODC-By (compilation) | N/A | open-web-math project |
| SWE-Gym | 11 GitHub repos | Docker env → Test execution → Gold patches | MIT (dataset) + per-repo | Verified permissive | SWE-Gym team |
| OpenHands-SFT | SWE-Gym envs | Agent rollout → Success filter | MIT | Inherits SWE-Gym | SWE-Gym team |
| Code-Feedback | Public GitHub Python | Code exec → Error capture → Fix gen | Apache-2.0 | Seeds traceable | m-a-p |
| Nemotron-Pivot | Terminal-Bench ATCB tasks | Teacher (GLM-5.1) → Verifier pass | CC-BY-4.0 | Fictional scenarios | NVIDIA |
| Magicoder-OSS | Public GitHub repos | Seed extraction → GPT-3.5 instruction gen | MIT | Seeds traceable | UIUC |
| NuminaMath-CoT | Competition problems | Curation → CoT gen/verify → Dedup | Apache-2.0 | Problems public domain | Project Numina |
| HelpSteer2 | Human prompts | Response gen → Human annotation | CC-BY-4.0 | Human data | NVIDIA |
| oasst1 (reserve) | Crowdsourced chat | Moderation → Tree structure | Apache-2.0 | Human data | OpenAssistant |

---

## Licence Obligations

| Obligation | Sources | Compliance Plan |
|---|---|---|
| Attribution | FineWeb-Edu, OpenWebMath, HelpSteer2, Nemotron-Pivot | Attribution manifest; model card |
| Licence copy | SWE-Gym, OpenHands-SFT, Code-Feedback, Magicoder-OSS, NuminaMath-CoT, oasst1 | Include licence texts in distribution |
| Commercial use | All selected | All permit commercial use |
| Derivative works | All selected | All permit (model training = derivative) |
| Share-alike | **None** | No share-alike sources in compliant selection |

---

## Provenance Gaps

| Source | Gap | Risk | Mitigation |
|---|---|---|---|
| FineWeb-Edu | Upstream page licences unknown | Some pages may have restrictive terms | ODC-By covers compilation; document assumption |
| Code-Feedback | GPT-3.5-Turbo generated fixes | OpenAI output terms may apply | Apache-2.0 on dataset; document generation method |
| Nemotron-Pivot | GLM-5.1 teacher outputs | Z.ai terms may restrict commercial use | Card states commercial OK; verify Z.ai terms |
| Magicoder-OSS | GPT-3.5-Turbo instructions | OpenAI output terms may apply | MIT on dataset; seeds from permissive repos |

---

## Rejected Sources — Licence Failure Details

| Source | Licence | Failure | §6.3 Verdict |
|---|---|---|---|
| Wikipedia | CC-BY-SA-3.0 | Share-alike; no legal review | Auto-reject |
| Stack Exchange | CC-BY-SA-4.0 | Share-alike; no legal review | Auto-reject |
| The Stack v2 | Apache-2.0 + SWH agreement | Gated access | Auto-reject (§6.1) |
| stackv2_edu_filtered | LICENCE_UNCLEAR | No tag on card | Auto-reject (§6.3) |
| oi-uae/cyber-security | Research-only/NC | Non-commercial | Auto-reject |
| no_robots | CC-BY-NC-4.0 | Non-commercial | Auto-reject |
| The Pile | Mixed (Books3) | Copyright/DMCA | Auto-reject |

---

*End of Provenance Report*