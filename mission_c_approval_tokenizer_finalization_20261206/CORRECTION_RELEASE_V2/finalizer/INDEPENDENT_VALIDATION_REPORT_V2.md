# Independent Validation Report V2

Generated: `2026-12-07T12:23:52Z`

**Verdict:** PASS  
**Release disposition:** BLOCKED_PENDING_APPROVALS  
**Training authorized:** NO

- Checks: 31 PASS, 0 FAIL, 4 NOT_RUN
- Failures: 0
- Limitations: 4

## Checks

| ID | Status | Check |
|---|---|---|
| P01 | PASS | Mission C closeout manifest unchanged |
| P02 | PASS | Pre-correction workspace manifest unchanged |
| P03 | PASS | 42 promoted clean compressed files unchanged |
| P04 | PASS | Raw corpus inventory unchanged |
| P05 | PASS | MINK git HEAD and working-tree status match baseline |
| L01 | PASS | Candidate accounting 130 = 0 accepted + 46 excluded + 84 held |
| L02 | PASS | 109 licence evidence rows / 37 sources are size+SHA verified |
| L03 | PASS | 8 mixed-licence filter artifacts match Mission C hashes |
| L04 | PASS | LOCAL-001 filter leak test and exact retained size |
| L05 | PASS | LOW-006 filter leak test and exact retained size |
| L06 | PASS | SCI-021 filter leak test, 212 retained, 22 excluded, exact size |
| C01 | PASS | Full-corpus integrity audit is PASS with exact totals |
| C02 | PASS | All 615,224 flagged and 6,903/7,257 benchmark hashes found in corpus |
| C03 | PASS | Fresh 3-dataset re-audit matches the full integrity audit |
| R01 | PASS | 42 privacy parts reconcile to state and expected actions |
| R02 | PASS | All privacy rows use detector 4.0.0 |
| R03 | PASS | Benchmark parts equal the 6,903-record v4 manifest and are a V3 subset |
| R04 | PASS | Per-rule class hits total 708,992 and are not unique-record counts |
| R05 | PASS | 23/23 v4 privacy regression fixtures |
| R06 | PASS | 7/7 v4.1 integrity tests pass |
| R07 | PASS | Bounded match-limit sample recorded; full census NOT_RUN |
| R08 | NOT_RUN | v4.1 full-corpus match-limit census |
| R09 | NOT_RUN | v4.1 full-corpus privacy scan |
| R10 | NOT_RUN | Redacted training corpus production |
| E01 | PASS | Evaluation V3/V4/union set reconciliation |
| E02 | PASS | Evaluation manifest V2 counts and suite scopes are internally consistent |
| E03 | PASS | All evaluation referenced files exist with matching size+SHA-256 |
| E04 | NOT_RUN | Task-level evaluation carving and full decontamination |
| F01 | PASS | Eligible corpus V2: 42 datasets, reconciled totals, empty allowlist |
| F02 | PASS | SCI-021 22-row exclusion: all present in promoted clean, none retained |
| F03 | PASS | Finalizer V2: blocked, 42 complete decisions, zero eligible records |
| A01 | PASS | All 10 approvals PENDING, register complete, no approval data |
| T01 | PASS | Tokenizer contract: 48k model, params exact, production tokenizer absent |
| T02 | PASS | Tokenizer plan ready-not-executed with 10 candidates |
| M01 | PASS | Release SHA-256 manifest covers every release file and verifies |

## Limitations (not passes)

- **R08** — v4.1 full-corpus match-limit census: Bounded sample only; full 44.6 GB regex census estimated ~14 hours and is NOT_RUN.
- **R09** — v4.1 full-corpus privacy scan: v4.1 has 7 passing integrity tests but has not been run on the full corpus; v4.0 remains historical evidence.
- **R10** — Redacted training corpus production: No redacted corpus artifact exists; privacy actions are recorded but not applied.
- **E04** — Task-level evaluation carving and full decontamination: EVAL-001 task carving NOT_PERFORMED; normalized-text/task-ID/reference-solution/near-duplicate/semantic matching NOT_IMPLEMENTED; complete decontamination not certified.

## Protected assets

- mission_c_closeout: 51/51 manifest entries verified
- pre_correction_workspace: 165/165 manifest entries verified
- promoted_clean: 42/42 compressed files match promotion verification
- raw_inventory: 42 datasets / 8100 files / 21801459256 bytes
- mink_git_head: 08cdc8cf8cac2abfa5057f8a59a142bfd5572cbc
- mink_git_status: matches pre-mission baseline

No approval is inferred. The training allowlist is empty and token counts are NOT_MEASURED.
