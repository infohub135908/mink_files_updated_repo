# MICROCORE Revision 7 — Unresolved Shortfalls

**Audit Date:** 2026-11-17  
**Principle:** Honest documentation of gaps; no concealment; no fabrication.

---

## Base Pretrain Shortfalls (15.0B Target)

| Category | Target | Compliant Allocated | Shortfall | % Gap | Root Cause |
|---|---:|---:|---:|---:|---|
| Multilingual source code & repo context | 8.0B | 0 | **8.0B** | 100% | No permissive multilingual code source; The Stack v2 gated; stackv2_edu_filtered license unclear |
| CS, OS, Terminal foundations | 1.7B | 260M | **1.44B** | 85% | Only Nemotron-Pivot (terminal) + SWE-Gym (env specs) |
| Defensive cybersecurity | 0.9B | 0 | **0.9B** | 100% | No cybersecurity source; Fenrir synthetic, cybersec-master gated |
| Software engineering & repo maintenance | 1.4B | 11M | **1.39B** | 99% | Only SWE-Gym env specs + 491 OpenHands trajectories |
| Computing-related scientific research | 0.6B | 350M | **0.25B** | 42% | OpenWebMath partial |
| Computational mathematics | 0.9B | 1.25B* | **0** | 0% | OpenWebMath over-allocated (15B pool) |
| Advanced technical English & prof. work | 0.7B | 1.35B* | **0** | 0% | FineWeb-Edu over-allocated (8.58B pool) |
| General technical foundations | 0.8B | 800M* | **0** | 0% | FineWeb-Edu allocated |
| **TOTAL** | **15.0B** | **~2.56B unique** | **~12.44B** | **83%** | |

*Over-allocations from same pools (FineWeb-Edu, OpenWebMath) — after single-primary-category and dedup, real fill ~17%.

### Language-Specific Code (7.60B Target)

| Language | Target | Allocated | Shortfall | % Gap |
|---|---:|---:|---:|---:|
| Python | 1.00B | 42M | 958M | 96% |
| JavaScript | 750M | 0 | 750M | 100% |
| TypeScript | 650M | 0 | 650M | 100% |
| C++ | 600M | 0 | 600M | 100% |
| Java | 500M | 0 | 500M | 100% |
| C | 450M | 0 | 450M | 100% |
| Go | 400M | 0 | 400M | 100% |
| Rust | 400M | 0 | 400M | 100% |
| C# | 400M | 0 | 400M | 100% |
| SQL | 350M | 0 | 350M | 100% |
| Bash | 300M | 160M | 140M | 47% |
| PHP | 250M | 0 | 250M | 100% |
| HTML | 250M | 0 | 250M | 100% |
| Kotlin | 180M | 0 | 180M | 100% |
| R | 180M | 0 | 180M | 100% |
| YAML | 170M | 0 | 170M | 100% |
| Ruby | 150M | 0 | 150M | 100% |
| CSS | 150M | 0 | 150M | 100% |
| Swift | 150M | 0 | 150M | 100% |
| Dart | 120M | 0 | 120M | 100% |
| Lua | 100M | 0 | 100M | 100% |
| MATLAB | 100M | 0 | 100M | 100% |
| **TOTAL** | **7.60B** | **202M** | **7.40B** | **97%** |

**21 of 22 languages at 0% base pretrain coverage.**

---

## Downstream Shortfalls

### Agent Adaptation (500M Target)

| Source | Allocated | Pool | Shortfall vs Target |
|---|---:|---:|---:|
| Nemotron-Pivot | 100M | 159.8M | |
| Code-Feedback | 70M | 85.9M | |
| SWE-Gym | 9.3M | 9.3M | |
| OpenHands-SFT | 1.4M | 1.4M | |
| **Total** | **180.7M** | **256.4M** | **319.3M (64%)** |

**Gaps:** No function calling, no structured API data, no GUI, no long-horizon (>100 steps), 22 languages not covered.

### SFT (300M Target)

| Source | Allocated | Pool | Shortfall vs Target |
|---|---:|---:|---:|
| Magicoder-OSS | 42.3M | 42.3M | |
| NuminaMath-CoT | 40M | 844.6M | |
| oasst1 | 26.1M | 26.1M | |
| **Total** | **108.5M** | **913M** | **191.5M (64%)** |

**Gaps:** No cybersecurity instruction, no OS instruction, no terminal instruction, no professional writing instruction, 20 languages not covered.

### Preference (100M Target)

| Source | Allocated | Pool | Shortfall vs Target |
|---|---:|---:|---:|
| HelpSteer2 | 8.1M | 8.1M | |
| **Total** | **8.1M** | **8.1M** | **91.9M (92%)** |

**Gaps:** No code preference, no cybersecurity preference, no terminal preference, no technical preference.

---

## Structural/Process Shortfalls

| Shortfall | Impact | Resolution |
|---|---|---|
| **No MICROCORE tokenizer** | All token counts provisional; cannot finalize budgets | Build tokenizer from 22-language + domain sample |
| **Cross-source dedup not run** | True unique token count unknown; budgets inflated | Implement exact hash + MinHash + AST fingerprint pipeline |
| **Subsampling methods undefined** | 70M/100M/40M/350M/900M/600M/1.2B/800M allocations arbitrary | Design stratified subsampling per source |
| **Scala in Rev 6 data** | Contaminates language accounting | Purge all Scala entries (done in Rev 7) |
| **Share-alike sources excluded** | 1.4B pretrain tokens lost | Legal review or accept exclusion |
| **No cybersecurity source** | 0.9B domain gap | Find permissive source (CISA KEV, OWASP, NVD, Juliet) |
| **No CS foundations source** | 1.5B domain gap | Curate permissive CS textbook/OCW corpus |
| **No OS source** | 1.5B domain gap | xv6, FreeBSD/Linux docs (permissive), man pages |
| **No repo maintenance source** | 1.0B domain gap | GitHub PR/review/commit data (permissive filter) |
| **No professional writing source** | 0.76B domain gap | Technical docs, RFCs, design docs, incident reports |
| **No long-horizon trajectories** | 0.34B domain gap | TerminalHorizon, recursive task synthesis, verified traces |
| **Benchmark quarantine not implemented** | Eval contamination risk | Hash-level quarantine for 5 eval sets |
| **Nemotron-Pivot length > context** | 10K token prompts exceed 750M context | Length curriculum / truncation strategy |

---

## Unverified Candidates That Could Fill Gaps

| Candidate | Gaps Addressed | Blockers | Effort |
|---|---|---|---|
| The Stack v2 | 8B code (22 langs), SE, repo maintenance | Gate + SWH agreement | HIGH (legal) |
| stackv2_edu_filtered | 2.5B educational code | License tag confirmation | MEDIUM |
| FineWeb (full) | General web, CS, prof work | MICROCORE filtering pipeline | MEDIUM |
| Dolmino subsets | Technical web, CS, prof work | Per-subset license verification | MEDIUM |
| GitHub permissive crawl | 22-language code, SE, repo maintenance | Licence detection pipeline | HIGH (engineering) |
| Nemotron-Terminal-Corpus | Terminal, long-horizon | Full inspection + token sample | LOW |
| CISA KEV / NVD / OWASP | Cybersecurity | Licence verification (gov works often PD) | LOW |
| xv6 / OS docs | OS foundations | Licence verification | LOW |
| arXiv CS subset (permissive) | CS foundations, scientific research | Per-paper licence check | MEDIUM |
| RFC / IETF docs | Professional work, networking | Public domain / permissive | LOW |

---

## Honest Assessment

**The compliant corpus covers ~17% of base pretrain target, ~36% of agent target, ~36% of SFT target, ~8% of preference target.**

**The 15B target is not met. The shortfall is 12.44B base pretrain tokens (83%).**

This is not a failure of the audit — it is the reality of available permissive data. The path to 15B requires either:
1. **Legal review approving CC-BY-SA** (Wikipedia + Stack Exchange = 1.4B immediate)
2. **Clearing The Stack v2 gate** (8B code tokens across 22 languages)
3. **Building permissive GitHub crawl** (engineering effort, scalable)
4. **Accepting subset-level verification debt** (Dolmino, Tulu-3, Proof-Pile-2)

**No amount of re-analysis creates data that does not exist or changes licence terms.**

---

*End of Unresolved Shortfalls*