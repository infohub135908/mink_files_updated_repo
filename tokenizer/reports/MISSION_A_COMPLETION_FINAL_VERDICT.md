# MISSION A COMPLETION — FINAL VERDICT (REVISED)

## Status

**MISSION A: COMPLETE for its original scope.**
**Current storage verdict: see `MISSION_A2_REPORT.md`.**

This document originally claimed that Mission A had eliminated all storage
scaling problems and that v2 random access was O(1). That was not accurate.
Mission A.2 subsequently found and fixed four quadratic behaviours and replaced
the PID-based writer lease. This revision keeps the accurate historical record
and explicitly corrects the overstated claims.

## What Mission A Delivered

* Staging-directory writes with one atomic `os.replace()` publication.
* An append-only, SHA-256-chained commit log with fsync-before-commit.
* Source-verified resume over the committed prefix.
* Derived offsets by default, with an optional stored-offset mode.
* Manifest + SEAL integrity over every published file.
* Fault-injection tests for process crashes at writer, recovery, and
  publication boundaries.

These mechanisms remain in format v3. The v3 work changed how indexes and
locks are implemented, not the publication or integrity model.

## Corrections to the Original Report

| Original claim | Actual v2 behaviour | Current v3 behaviour |
|---|---|---|
| Random access used direct seek via index byte offsets | `get_document()` scanned `index.jsonl` from the first record, O(N) | Published `index.off`; one 32-byte record plus one JSONL line, O(1) |
| Duplicate rejection was a simple index check | Scanned prior index records per document, O(N²) | SQLite primary key in the staging catalog, O(log N) |
| Final index validation was linear | Rescanned the index per record, O(N²) | One pass plus disk-backed uniqueness, O(N log N) |
| Resume verification was efficient | Reopened and scanned `ordinal + 1` lines per committed document, O(N²) | Sequential cursor plus rolling source hash, O(N) |
| Writer lock was robust against PID reuse | Bespoke PID/host lease with stale reclaim | OS file lock (`msvcrt.locking` / `fcntl.flock`); payload is diagnostic only |
| OS crash behaved like process termination | Not tested; directory metadata durability was not established | Still not claimed; only process-crash recovery is tested |
| Peak memory was under 2.5 MB | Measured with `tracemalloc` only, excluding interpreter and OS memory | A.2 measures OS peak working set: 55–82 MiB for 64–512 MiB shards |

The original report also described "13 failpoints"; the current suite exercises
25 writer, 4 recovery, and 2 resume failpoints.

## Defect Resolution (Historical)

| Defect | Correction | Status |
|---|---|---|
| Syntax errors in `streaming.py` type annotations | Added missing brackets | Fixed |
| `encode_documents` captured the wrong initial committed count on resume | Capture the initial committed count before writing | Fixed |
| Offset validation rejected special tokens `(-1, -1)` | Allow `(-1, -1)` for special tokens | Fixed |
| Stored offset encoding failed for `-1` | Encode `-1` as `UINT64_MAX` | Fixed |
| PID-based lock could mis-handle a reused PID | Replaced with OS-level file locks in A.2 | Fixed |

## Historical Test Record

At the end of the original Mission A pass, 34 script-based checks passed:
6 original suites, 13 crash failpoints, 7 source-identity cases, 4 memory
checks, and 4 offset-optimization checks. Those scripts were run directly, not
through pytest.

The suite has since expanded to 59 pytest-collected tests plus 31 failpoint
subprocess runs. Current results are recorded in `MISSION_A2_TEST_MATRIX.md` and
`MISSION_A2_REPORT.md`.

## Readiness for Mission B

Mission B may rely on the v3 storage contract:

* IDs 0/1/2 are PAD/BOS/EOS; IDs 3–258 are raw bytes.
* The JSONL index is authoritative; `index.off` and the writer catalog are
  derived and rebuildable.
* Published shards are immutable; one writer per shard is enforced by an OS
  lock.
* Process-crash recovery is tested; power-loss durability is not claimed.
* v1 and v2 shards remain readable; v2 → v3 migration copies rather than
  mutates the source.

These guarantees are sufficient for the Mission B prototype, which trains from
an ordered document corpus and does not depend on storage random access during
training.
