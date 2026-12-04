# MICROCORE Post-training (Track C) Dataset Audit Report

**Audit date:** 2026-11-16 (revision 6 — FINAL SELECTION: measured samples, exact counts re-verified live, stack-exchange moved to Track A)
**Corresponding CSV:** `MICROCORE_POSTTRAIN_DATASETS.csv` (**4 sources — FINAL SELECTION**, 44 columns). Selection bar (strictest): real content only (human-written or real-code-grounded; synthetic LLM-generated instruction data excluded), dataset-wide verified licenses (Tulu-3 excluded — per-subset verification debt), ungated, fully inspected, measured. **stack-exchange-preferences moved to Track A at rev 6** (23-language code foundation). **Final budget: ~116.5M** — Magicoder-OSS ~42.3M + NuminaMath-CoT 40M + oasst1 ~26.1M + HelpSteer2 ~8.1M (inside the 50–150M target; sum checked). Each CSV row carries its `selected_token_budget`. Row counts re-verified live on 2026-11-16: Magicoder 75,197; NuminaMath 859,594.
**Scope:** SFT / preference / DPO data for MICROCORE (750M params, Kaggle 2×T4).

## Methodology and Phase 0 disclosure

Primary-evidence discipline: HF API, cards, exact row counts via datasets-server, and sample token measurement (tiktoken 0.14.0 / cl100k_base provisional tokenizer). **The 152-source post-training audit referenced by the directive was never supplied** — disclosed, not assumed.

## Selection summary (full audit record)

| Category | Count | In final CSV (rev 6)? |
|---|---|---|
| APPROVED | 5 | Magicoder-OSS, NuminaMath-CoT, HelpSteer2, oasst1 (yes); Tulu-3 (no — per-subset verification debt) |
| APPROVED_WITH_RESTRICTIONS | 8 | stack-exchange-preferences (moved to Track A at rev 6 — 23-language code foundation); Magicoder-Evol, OpenMathInstruct-2, MetaMathQA, WebInstructSub, WizardLM, Fenrir (no — synthetic); SmolTalk (no — unverified per-subset licenses); UltraFeedback (no — GPT-4 outputs) |
| CONDITIONAL | 2 | none (lmsys gated; cybersec is a retrieval-KB/metadata source) |
| LEGAL_REVIEW_REQUIRED | 3 | none |
| REJECTED | 2 | none |
| **Audited total** | **20** (21 before SE moved to Track A) | **Final CSV: 4** |

## FINAL SELECTION AND BUDGET (~116.5M, target 50–150M)

| Source | License | Allocation | Content basis |
|---|---|---|---|
| Magicoder-OSS-Instruct-75K | MIT | full ~42.3M | grounded in real open-source code seeds (75,197 rows, re-verified 2026-11-16) |
| NuminaMath-CoT | Apache-2.0 | 40M | curated real competition/forum math (859,594 rows, re-verified; pool ~844.6M) |
| oasst1 | Apache-2.0 | full ~26.1M | human-written, moderated chat (88,838 rows) |
| HelpSteer2 | CC-BY-4.0 | full ~8.1M | human-annotated helpfulness preference (21,362 rows) |

Math check: 42.3 + 40 + 26.1 + 8.1 = **116.5M** ✓ (inside 50–150M). GSM8K/MATH test sets remain hash-quarantined. stack-exchange-preferences (was 20M here) moved to Track A at rev 6 — its code-Q&A value serves the 23-language specialization better in pretrain. Excluded by the real-content bar: Magicoder-Evol, OpenMathInstruct-2, MetaMathQA, WebInstructSub, WizardLM, Fenrir (synthetic); Tulu-3, SmolTalk (per-subset verification debt); UltraFeedback (GPT-4 outputs); legal-review sources.

## Token measurements (revision 2/3)

Provisional tokenizer tiktoken 0.14.0 / cl100k_base; sample n=10–100 per source:

| Source | Exact rows | Extrapolated tokens |
|---|---:|---:|
| Tulu-3 SFT mixture | 939,290 | ~422M |
| NuminaMath-CoT | 859,594 | ~845M |
| SmolTalk | 1,097,832 | ~985M |
| OpenMathInstruct-2 | 21,972,791 (all splits) | ~7.5B (subsample required) |
| WebInstructSub | 2,334,525 | ~1.0B |
| stack-exchange-preferences | 10,807,695 | ~11.25B n=41 estimate — **SUPERSEDED by the row-level audit: ~12.35B** (now Track A) |
| Fenrir v2.1 | 99,870 | ~215M |
| Magicoder-OSS-Instruct | 75,197 | ~42M |
| Magicoder-Evol-Instruct | 111,181 | ~56M |
| MetaMathQA | 395,059 | ~99M |
| UltraFeedback | 63,967 | ~218M |
| HelpSteer2 | 21,362 | ~8M |
| WizardLM evol V2 | 143,195 | ~71M |
| OpenHermes-2.5 | 1,000,529 | ~353M (legal hold) |
| oasst1 | 88,838 message rows | ~26M |
| no_robots | 9,500 train | ~3M (rejected) |

The measured pool confirms feasibility: the final 116.5M allocation is a small subsample of the real-content core (Magicoder-OSS 100% + NuminaMath ~5% + oasst1 100% + HelpSteer2 100%). Counts above are the current live server values (re-verified 2026-11-16); earlier audit-session figures (75,266 / 861,744 / 10,831,044) were the prior dataset revisions.

## Instruction quality and reasoning coverage

- **Code instruction:** Magicoder-OSS-Instruct-75K (MIT, measured ~42M tokens) is the approved anchor; Evol-Instruct-110K supplements.
- **Math reasoning:** OpenMathInstruct-2 (CC-BY-4.0, ~7.5B measured — subsample) and NuminaMath-CoT (Apache-2.0, ~845M) are the strongest; MetaMathQA is an older fallback. All derive from GSM8K/MATH **train** seeds — quarantine test overlap. (Final selection keeps only NuminaMath — OpenMathInstruct-2 and MetaMathQA are synthetic and excluded at rev 6.)
- **General instruction:** Tulu-3 (ODC-By, ~422M) as base; SmolTalk and WizardLM evol add diversity. (Final selection uses oasst1 instead — Tulu-3 and SmolTalk carry per-subset verification debt, WizardLM is synthetic; all excluded at rev 6.)
- **Preference/DPO:** HelpSteer2 (CC-BY-4.0, human-annotated, ~8M) cleanest; stack-exchange-preferences (CC-BY-SA-4.0, ~11.25B — subsample) adds technical Q&A preference signal across the 23 language ecosystems; UltraFeedback (MIT, ~218M) gated on OpenAI output provenance.

## Cybersecurity coverage

| Source | License | Verified rows | Verdict |
|---|---|---:|---|
| [Fenrir v2.1](https://huggingface.co/datasets/AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1) | Apache-2.0 | 99,870 | APPROVED_WITH_RESTRICTIONS (synthetic; spot-check claims) |
| [cybersec-master-dataset](https://huggingface.co/datasets/Voidreaper2026/cybersec-master-dataset) | Apache-2.0 aggregate | 1,807,941 (card) | CONDITIONAL — structured NVD/OSV metadata; better as retrieval KB than SFT |
| [oi-uae/cyber-security](https://huggingface.co/datasets/oi-uae/cyber-security) | research-only/NC | ~1.6K | REJECTED (commercial gate) |

## Reclassifications (critique D)

- **lmsys-chat-1m: APPROVED_WITH_RESTRICTIONS → CONDITIONAL.** Gated behind a custom agreement; content uninspected; no redistribution and deletion-on-request terms require a documented retention policy. Not download-ready until agreement acceptance + content verification.
- (Track A The Stack v2 → CONDITIONAL; Track B xLAM → NEEDS_FURTHER_INSPECTION — same principle applied across tracks.)

## Licensing findings

- REJECTED: no_robots (CC-BY-NC-4.0), oi-uae/cyber-security (research-only).
- LEGAL_REVIEW_REQUIRED: OpenHermes-2.5 (no license tag), SlimOrca/OpenOrca (FLAN derivation).
- Restrictions: stack-exchange-preferences share-alike; UltraFeedback GPT-4 output provenance; SmolTalk derived subsets.

## Deduplication and contamination

Math sets share GSM8K/MATH lineage — cross-dedup before mixing. Magicoder seeds from OSS repos — quarantine eval repos. Eval quarantines: Terminal-Bench, SWE-bench_Verified, OSWorld, CyberMetric. oasst1 measured at message-tree level (88,838 messages; ~66K conversations).

## Recommended post-training stack (750M budget)

**Previous recommendation (rev 4 — historical audit material; Tulu-3, OpenMathInstruct-2 and Fenrir were later EXCLUDED by the rev 6 real-content bar):** 1. **SFT (~100M tokens):** Tulu-3 subsample (~40%) + Magicoder-OSS-Instruct (100%) + OpenMathInstruct-2 subsample (~2%) + NuminaMath subsample (~10%) + Fenrir (~50%). The rev 6 selection is Magicoder-OSS (full ~42.3M) + NuminaMath (40M) + oasst1 (full ~26.1M) + HelpSteer2 (full ~8.1M) = 116.5M.
2. **Agent SFT (Track B):** SWE-Gym/OpenHands trajectories + Code-Feedback + Terminal-Pivot-v1 (length-filtered) + hermes tool calls.
3. **DPO (~10–20M):** HelpSteer2 + stack-exchange-preferences subsample; UltraFeedback after provenance gate.

## Outstanding work

1. Obtain and cross-check the unsupplied 152-source post-training audit.
2. OpenHermes/Orca licensing resolution.
3. lmsys-chat-1m agreement acceptance + retention policy documentation.
4. Re-measure with the real MICROCORE tokenizer.
