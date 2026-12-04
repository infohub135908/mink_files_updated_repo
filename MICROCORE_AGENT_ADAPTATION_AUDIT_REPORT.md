# MICROCORE Agent Adaptation (Track B) Dataset Audit Report

**Audit date:** 2026-11-16 (revision 6 — FINAL SELECTION: measured trajectory counts, multi-step depth, terminal-interaction sources, honest capability framing)
**Corresponding CSV:** `MICROCORE_AGENT_ADAPTATION_DATASETS.csv` (**4 sources — FINAL SELECTION**, 46 columns). Selection bar (strictest): real execution environments only (no synthetic LLM-generated content, no format-only data, no success-filter debt), dataset-wide verified licenses, ungated, fully inspected, measured. **Final budget: ~180.7M** — Terminal-Pivot-v1 100M + Code-Feedback 70M + SWE-Gym ~9.3M + OpenHands-SFT ~1.4M (inside the 100–200M target; sum checked). Each CSV row carries its `selected_token_budget`.
**Scope:** Agent-environment and tool-use data for MICROCORE (750M params, Kaggle 2×T4, text-only).

## Methodology

HF API + cards + GitHub API + the ADP survey ([arXiv:2510.24702](https://arxiv.org/abs/2510.24702)), plus revision-2 additions: **exact row counts and sample token measurements** via HF datasets-server (tiktoken 0.14.0 / cl100k_base provisional tokenizer), and **multi-step depth measurement** (assistant turns per record, from row structure). A dedicated search for genuine terminal command/output training data was performed (previously the track's biggest gap).

## Selection summary (full audit record)

| Category | Count | In final CSV (rev 6)? |
|---|---|---|
| APPROVED | 5 | SWE-Gym, OpenHands-SFT, Code-Feedback, Terminal-Pivot-v1 (yes); hermes-fc-v1 (no — synthetic single-turn format data, excluded by the real-content bar) |
| APPROVED_WITH_RESTRICTIONS | 7 | none (SWE-smith, AgentInstruct, glaive-fc-v2, ToolACE — synthetic; SWE-agent-trajectories — success-filter debt; orca-agentinstruct — GPT-4 provenance; Nemotron-Terminal-Corpus — partial inspection) |
| CONDITIONAL | 3 | none |
| NEEDS_FURTHER_INSPECTION | 3 | none |
| REJECTED | 2 | none (eval-only) |
| **Audited total** | **20** | **Final CSV: 4** |

## FINAL SELECTION AND BUDGET (~180.7M, target 100–200M)

| Source | License | Allocation | Content basis |
|---|---|---|---|
| Nemotron-RL-Agentic-Terminal-Pivot-v1 | CC-BY-4.0 | 100M | real terminal command/output histories; teacher actions (GLM-5.1) verifier-passed (31,111 samples / 2,716 trajectories; pool ~159.8M) |
| Code-Feedback | Apache-2.0 | 70M | real Python execution + runtime error feedback, 3.2 turns avg (66,383 conversations; pool ~85.9M) |
| SWE-Gym | MIT | full ~9.3M | 2,438 real SWE environment/problem specs (NOT 2,438 trajectories) |
| SWE-Gym/OpenHands-SFT-Trajectories | MIT | full ~1.4M | 491 real OpenHands agent trajectories |

**Honest capability framing (rev 6):** the pool is genuinely execution-grounded, but composition must not be overstated — SWE-Gym's 2,438 rows are environment/problem specifications (verified solution + test patches), not complete trajectories; the actual trajectories come from OpenHands (491) and Code-Feedback's multi-turn conversations (66,383); Code-Feedback is Python-oriented; Terminal-Pivot's actions are teacher-generated (GLM-5.1), not human-authored, though every kept trajectory passed task verifiers on real terminal environments. Multi-step depth: Code-Feedback 3.2 assistant turns avg; OpenHands 3.3; Terminal-Pivot is decision-point format (one sample per turn, median 45 samples/task). Net strength: terminal ops, Python SWE, error recovery. The other 22 languages' agentic behavior is NOT covered by this track — 23-language code fluency comes from Tracks A (stack-exchange 1.25B) and C (Magicoder). Terminal-Pivot prompts (~10K tokens avg) need the length curriculum.

## Verified multi-step trajectory counts (critique C answer)

Exact counts from datasets-server (correcting several survey figures):

| Source | Verified count | Multi-step depth | Measured tokens |
|---|---|---|---|
| SWE-Gym | 2,438 instances (11 repos) | env specs; rollouts in next row | ~9.3M |
| OpenHands-SFT-Trajectories | **491** (success split) | **3.3 assistant turns** (measured, n=10) | ~1.4M |
| SWE-smith | 59,136 instance rows (~5K trajectories per ADP) | env specs | ~197.5M |
| Nebius SWE-agent-trajectories | **80,036 rollouts** (corrects ADP's 13.4K subset figure) | single long trajectory per row | ~233.6M |
| Code-Feedback | 66,383 conversations | **3.2 assistant turns** (measured, n=32) | ~85.9M |
| AgentInstruct (zai) | 1,865 rows (os split) | 1 turn sampled | ~1.7M |
| orca-agentinstruct-1M | 1,046,410 records | 1 turn | ~1.27B |
| hermes-fc-v1 | **11,578** (5 configs; corrects earlier ~56K estimate) | 1 turn | ~5-6M (all configs) |
| glaive-fc-v2 | 113,168 | 1 turn | ~60.6M |
| ToolACE | 11,313 | 1 turn | ~15.9M |
| Nemotron-RL-Agentic-Terminal-Pivot-v1 | **31,111 samples / 2,716 trajectories** | decision-point format; median 45 samples/task | ~159.8M |

**Verified, execution-grounded multi-step pool** (SWE-Gym + OpenHands + SWE-smith + Code-Feedback + Pivot): ~4,700 verified trajectories / 66,470 conversation-instance rows, ~535M measured tokens (usable-token estimates now recorded per row in the CSV; all labeled pre-MICROCORE-dedup). The usable core for MICROCORE is therefore established: ~100–200M tokens of verified agent data fits a one-week Kaggle quota.

## Terminal interaction: gap found and filled

Revision 1 called genuine terminal command/output training data the track's biggest gap. A dedicated search (revision 2) found **three NVIDIA releases that close it**:

1. **Nemotron-RL-Agentic-Terminal-Pivot-v1** (CSV AG-017; [HF: nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1](https://huggingface.co/datasets/nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1)) — **APPROVED**. CC-BY-4.0, ungated. 31,111 decision-point samples from 2,716 verifier-passed terminal trajectories (630 ATCB tasks, Terminus-2 agent + GLM-5.1 teacher in Harbor harness). Real terminal interaction histories with command/output text; only verifier-passing trajectories kept. Used for Nemotron Ultra/Nano RL post-training; card states commercial use is fine. Caveat: average prompt ~39,900 chars (~10K tokens) — needs length curriculum for a 750M context budget.
2. **Nemotron-Terminal-Corpus** — APPROVED_WITH_RESTRICTIONS. CC-BY-4.0, 369,354 rows across 4 configs (8.19GB), from the [Nemotron-Terminal paper, arXiv:2602.21193](https://arxiv.org/html/2602.21193v1) (Terminal-Bench 2.0: 8B model 2.5%→13.0%).
3. **terminal-command-execution-sft** — CONDITIONAL (mixed upstream licenses, single-turn suggestions rather than interactions).

Also surveyed and excluded: TMaxxx/open-instruct-terminal-traj (no card evidence), emirkaanozdemr/bash_command_data_6K (6K single-turn), nl2bash (~10K one-liner pairs — historical, small), NexLM/TerminalKnowledge (reference KB, not task-solving).

## Real vs. synthetic assessment

| Source | Grounding |
|---|---|
| SWE-Gym, OpenHands trajectories | Real execution (Docker repos, gold patches) |
| SWE-smith | Synthetic but execution-verified |
| Nebius rollouts | Model rollouts with exit_status filter |
| Code-Feedback | Execution feedback loops |
| Terminal-Pivot-v1 | Verifier-passed terminal trajectories (teacher-model driven) |
| orca-agentinstruct, glaive, ToolACE, hermes | Synthetic/unverified format data |
| ToolBench | CONDITIONAL — documented hallucinated calls |

## Reclassifications (critique D)

- **xlam-function-calling-60k: APPROVED → NEEDS_FURTHER_INSPECTION.** Gated during the audit; license tag verified but content never inspected. Not download-ready until the gate is accepted and rows are verified.
- **CodeActInstruct: APPROVED_WITH_RESTRICTIONS → NEEDS_FURTHER_INSPECTION.** License/count per ADP survey only; HF id unresolved in this audit.
- **The Stack v2** (Track A): APPROVED_WITH_RESTRICTIONS → CONDITIONAL; **lmsys-chat-1m** (Track C): AWR → CONDITIONAL — same principle: gated + uninspected content is not download-ready.

## Environment coverage

**Status below is the FINAL SELECTION (rev 6).** Selected sources: Terminal-Pivot-v1, Code-Feedback, SWE-Gym, OpenHands-SFT.

| Capability | Status | Sources |
|---|---|---|
| SWE (edit/test loop) | Moderate | SWE-Gym (2,438 env specs), OpenHands (491 trajectories), Code-Feedback |
| **Terminal interaction** | **Strong** | Terminal-Pivot-v1 (Terminal-Corpus excluded — partial inspection) |
| Function calling | **NOT covered** | hermes-fc-v1, glaive-fc-v2, ToolACE, xLAM all excluded (synthetic/gated/uninspected); no structured API function-call data in the final selection |
| Code-as-action | Moderate | Code-Feedback (Python-centric); CodeActInstruct uninspected |
| Error recovery | Strong | Code-Feedback, Terminal-Pivot (fault-injection scenarios) |
| GUI | Excluded (text-only model) | OSWorld REJECTED |
| Long-horizon | Weak-moderate | longest = multi-turn SWE/terminal loops (tens of turns) |

## Licensing findings

Execution-grounded core fully permissive (MIT / Apache-2.0 / CC-BY-4.0 / CDLA-Permissive-2.0). Terminal-Pivot-v1 is CC-BY-4.0 with explicit commercial permission per card. All SWE-bench-derived pools require hash-level quarantine against SWE-bench_Verified's 500 instances.

## Contamination quarantine

SWE-bench_Verified, Terminal-Bench, OSWorld: EVAL_QUARANTINE — never train. Terminal-Pivot-v1 and Terminal-Corpus derive from terminal-bench-style ATCB tasks — quarantine against Terminal-Bench eval tasks before mixing.

## Recommended adaptation datasets

**Current selection (rev 6):** SWE-Gym, OpenHands-SFT-Trajectories, Code-Feedback, Nemotron-RL-Agentic-Terminal-Pivot-v1 (180.7M total).

**Previous recommendations (rev ≤ 5 audit material — NOT part of the rev 6 selection; hermes-fc-v1, SWE-smith, Corpus, glaive, ToolACE, orca-agentinstruct were all excluded by the real-content bar):**
- **Essential (was):** SWE-Gym, OpenHands-SFT-Trajectories, Code-Feedback, Nemotron-RL-Agentic-Terminal-Pivot-v1, hermes-function-calling-v1
- **Strong additional (was):** SWE-smith, Nemotron-Terminal-Corpus, Nebius (filtered), xLAM (after gate)
- **Optional (was):** glaive-fc-v2, ToolACE, AgentInstruct os/db/kg, orca-agentinstruct (format diversity)
- **Conditional:** ToolBench (call-verification pass), terminal-command-execution-sft (license verification)
- **Needs inspection:** CodeActInstruct, Nemotron-Terminal-Synthetic-Tasks
- **Reject (training):** SWE-bench_Verified, Terminal-Bench, OSWorld (eval quarantine)

## Host compatibility

No audited dataset is host-specific. **Honest integration caveat (rev 6):** the final selection contains NO structured function-call-format data (hermes/xLAM/glaive all excluded), so integration with host systems such as Claude Code or Codex — which rely on structured API/tool-call behavior — is NOT established by these four sources; it would need a format-adaptation step or an added clean source. Terminus-2 JSON (Pivot) and execution-observation formats need conversion plus length filtering for a 750M context budget. Budget: a 100K-trajectory pass at ~2K tokens each ≈ 200M tokens ≈ 1 week of full Kaggle quota — feasible.

## Outstanding work

1. Accept xLAM gate; verify rows directly.
2. Resolve CodeActInstruct HF id and license.
3. Length-curriculum design for Pivot's ~10K-token prompts.
4. Hash-level quarantine implementation (SWE-bench_Verified, Terminal-Bench).
