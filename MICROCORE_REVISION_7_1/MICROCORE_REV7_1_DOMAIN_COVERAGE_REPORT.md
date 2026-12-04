# MICROCORE Revision 7.1 — Domain Coverage Report

**Audit Date:** 2026-11-17  
**Scope:** 13 specialist domains per Rev 7 specification §1.2

---

## Domain Coverage Matrix

| # | Domain | Target | Allocated | Fill % | Status | Primary Sources |
|---|---|---:|---:|---:|---|---|
| 1 | Python & Programming | 2.5B | 42M | 1.7% | 🔴 WEAK | Magicoder-OSS (SFT only) |
| 2 | Operating Systems | 1.5B | 160M | 10.7% | 🟡 PARTIAL | Nemotron-Pivot (terminal I/O) |
| 3 | Terminal Commands | 1.0B | 160M | 16.0% | 🟡 PARTIAL | Nemotron-Pivot (strongest) |
| 4 | Computer Science | 1.5B | 0 | 0% | 🔴 MISSING | Unmeasured in web/math |
| 5 | Cybersecurity | 1.0B | 0 | 0% | 🔴 **MISSING — CRITICAL** | None |
| 6 | Software Engineering | 1.5B | 11M | 0.7% | 🔴 WEAK | SWE-Gym + OpenHands |
| 7 | Repository Maintenance | 1.0B | 11M | 1.1% | 🔴 WEAK | Same as SE |
| 8 | Scientific Research (Computing) | 0.8B | 350M | 43.8% | 🟡 PARTIAL | OpenWebMath |
| 9 | Professional Work | 0.8B | 34M | 4.3% | 🔴 WEAK | HelpSteer2 + oasst1 |
| 10 | Long-Horizon Execution | 0.5B | 161M | 32.2% | 🟡 PARTIAL | Nemotron-Pivot + OpenHands |
| 11 | Recovery from Failure | 0.5B | 246M | 49.1% | 🟡 PARTIAL | Code-Feedback + Nemotron-Pivot |
| 12 | Advanced Technical English | 0.8B | 1.35B | 169% | 🟢 STRONG | FineWeb-Edu + OpenWebMath |
| 13 | Computational Mathematics | 1.0B | 390M | 39.0% | 🟡 PARTIAL | OpenWebMath + NuminaMath-CoT |

**Total Target:** 15.0B | **Total Allocated:** 2.72B | **Overall Coverage:** 18.1%

---

## Key Improvements Over Rev 7

1. **Domain CSV fixed**: TOTAL row now has correct 13 columns (was 14 due to extra comma)
2. **allocated_tokens column**: Now contains single integer values (was "1200000000+150000000" expressions)
3. **available_eligible_tokens**: Corrected for professional_work (34.2M not 26.1M+8.1M string)
4. **unique_records**: Corrected for software_engineering (2,929 not "2438+491" string)

---

## Depth Assessment

| Domain | Foundational | Intermediate | Advanced | Practical | Exercises | Verifiable |
|---|---|---|---|---|---|---|
| Python & Programming | ❌ | ❌ | ❌ | 🟡 (SFT) | ❌ | ❌ |
| Operating Systems | 🟡 (terminal) | ❌ | ❌ | 🟡 (terminal) | ❌ | ❌ |
| Terminal Commands | 🟢 | 🟢 | 🟡 | 🟢 | 🟡 | 🟡 |
| Computer Science | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |
| Cybersecurity | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |
| Software Engineering | 🟡 (env specs) | 🟡 (trajectories) | ❌ | 🟡 | ❌ | ❌ |
| Repository Maintenance | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |
| Scientific Research | 🟡 (math) | 🟡 (math) | ❌ | 🟡 (CoT) | 🟡 | 🟡 |
| Professional Work | 🟡 (chat) | ❌ | ❌ | 🟡 (preference) | ❌ | ❌ |
| Long-Horizon | 🟡 | 🟡 | ❌ | 🟡 | ❌ | 🟡 |
| Recovery from Failure | 🟢 | 🟢 | 🟡 | 🟢 | 🟡 | 🟡 |
| Advanced Tech English | 🟢 | 🟡 | ❌ | 🟡 | ❌ | ❌ |
| Computational Math | 🟢 | 🟡 | 🟡 | 🟡 | 🟢 | 🟡 |

---

## Priority Gaps

1. **Cybersecurity** — 1.0B needed, 0 available. No permissive source.
2. **Computer Science** — 1.5B needed, 0 measured. Unmeasured in web/math.
3. **Software Engineering** — 1.5B needed, 11M available. Only env specs + 491 trajectories.
4. **Repository Maintenance** — 1.0B needed, 11M available. No git workflow data.
5. **Operating Systems** — 1.5B needed, 160M available. Only terminal trajectories.

---

*End of Domain Coverage Report*