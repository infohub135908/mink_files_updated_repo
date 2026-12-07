# MINK Final Corpus Manifest (Mission: Corpus Approval & Tokenizer Finalization)

**Status:** BLOCKED_PENDING_APPROVALS
**Training Ready:** NO
**Date:** 2026-12-06

## Summary
- Candidate sources: 130 (100 families)
- Accepted: 0
- Excluded: 46
- Held: 84
- Acquired datasets: 42 (41 non-empty + 1 unsupported)
- Recovered records: 6,973,883
- Recovered UTF-8 bytes: 44,592,208,994
- MINK tokens: NOT_MEASURED
- Production tokenizer: NONE

## Gates
- A-01..A-05: Legal/licensing — PENDING
- A-06: Privacy policy — PENDING (full scan in progress)
- A-07: Evaluation manifest — PENDING (provisional only)
- A-08: Production tokenizer — PENDING (no eligible corpus)
- A-09: Residual risks — PENDING
- A-10: Final acceptance — PENDING (blocked by A-01..A-09)

## Notice Pack
SCI-021 PDEBench MIT notice and attribution preserved in licensing/staging/SCI-021_notice_pack/

## Tokenizer
Contract verified on synthetic v512 (34/34 PASS). Production tokenizer requires A-01..A-07, then A-08.

## Next Steps
1. Resolve A-01..A-09 with explicit human decisions.
2. Complete full-corpus privacy scan.
3. Confirm authoritative evaluation manifest (A-07).
4. Train and freeze production tokenizer (A-08).
5. Tokenize final eligible corpus.
6. Finalizer + independent validator pass.
7. A-10: Final corpus acceptance.

See FINAL_APPROVAL_DECISION_PACKET.md for all ten decisions.
