"""Bounded targeted match-limit sample for the v4 detector.

The full-corpus regex census would cost ~14 hours at the measured ~0.8-1.0 MB/s
throughput. This script reads a bounded window per dataset:

  * at most 300 records or 20 MB of text, whichever comes first (but always at
    least 20 records when available);
  * measures exact MASTER match counts (early stop at 201) for the first 20
    records and the 3 longest records inside the window;
  * records whether the historical 200-match threshold was reached.

Results are explicitly a sample, not a full-corpus census.
"""
from __future__ import annotations

import gzip
import json
import os
import sys
import time

W = r"D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206"
CLEAN = r"D:\mink_mission_staging\clean"
CQA = r"D:\mink_mission_staging\audit\content_quality_audit.json"
OUT = os.path.join(W, "CORRECTION_RELEASE_V2", "privacy", "match_limit_sample.json")
sys.path.insert(0, os.path.join(W, "scripts"))
import mink_detectors as det  # noqa: E402

FIRST_N = 20
LONG_N = 3
WINDOW_RECORDS = 300
WINDOW_BYTES = 20_000_000


def count_matches(text: str) -> tuple[int, bool]:
    n = 0
    for _ in det.MASTER.finditer(text):
        n += 1
        if n > det.MAX_MATCHES_PER_RECORD:
            return n, True
    return n, False


def sample_dataset(ds: str, dataset_max_len: int) -> dict:
    t0 = time.time()
    path = os.path.join(CLEAN, ds + ".clean.jsonl.gz")
    window = []
    bytes_read = 0
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            obj = json.loads(line)
            text = obj.get("text") or ""
            sha = obj.get("sha256") or ""
            window.append((sha, text))
            bytes_read += len(text.encode("utf-8"))
            if len(window) >= WINDOW_RECORDS or (bytes_read >= WINDOW_BYTES and len(window) >= FIRST_N):
                break

    measured = []
    seen = set()
    candidates = [(r, "first") for r in window[:FIRST_N]]
    longest = sorted(window, key=lambda r: len(r[1]), reverse=True)[:LONG_N]
    candidates += [(r, "long") for r in longest]
    for (sha, text), label in candidates:
        if sha in seen:
            continue
        seen.add(sha)
        n, reached = count_matches(text)
        measured.append({
            "sample": label, "sha256": sha, "text_chars": len(text),
            "matches": n, "match_limit_reached": reached,
        })

    mx = max((m["matches"] for m in measured), default=0)
    return {
        "dataset_id": ds,
        "dataset_max_text_chars": dataset_max_len,
        "window_records": len(window),
        "window_utf8_bytes": bytes_read,
        "records_measured": len(measured),
        "max_matches_observed": mx,
        "match_limit_reached_any": any(m["match_limit_reached"] for m in measured),
        "samples": measured,
        "seconds": round(time.time() - t0, 2),
    }


def main() -> int:
    cqa = json.load(open(CQA, encoding="utf-8"))
    results = []
    for ds in sorted(cqa["datasets"]):
        meta = cqa["datasets"][ds]
        max_len = (meta.get("lengths") or {}).get("max") or 0
        if not max_len:
            results.append({"dataset_id": ds, "records_measured": 0,
                            "max_matches_observed": 0, "match_limit_reached_any": False,
                            "samples": []})
            continue
        r = sample_dataset(ds, max_len)
        results.append(r)
        print(f"{ds}: window={r['window_records']} measured={r['records_measured']} "
              f"max_matches={r['max_matches_observed']} limit={r['match_limit_reached_any']} "
              f"sec={r['seconds']}", flush=True)
    out = {
        "schema": "mink_match_limit_sample/2",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "detector_rules_version": "mink-privacy-scan-4.0.0",
        "max_matches_per_record": det.MAX_MATCHES_PER_RECORD,
        "sampling_policy": (f"bounded window <= {WINDOW_RECORDS} records / {WINDOW_BYTES} bytes; "
                            f"measure first {FIRST_N} + {LONG_N} longest in window"),
        "full_corpus_census": "NOT_RUN",
        "full_corpus_census_reason": (
            "Measured detector throughput is ~0.8-1.0 MB/s on long records; a full "
            "44.6 GB regex census would require ~14 hours. The corrected v4.1 scanner "
            "adds match_limit_reached and checkpointing for a future full run."
        ),
        "datasets": results,
        "totals": {
            "datasets": len(results),
            "records_measured": sum(r["records_measured"] for r in results),
            "max_matches_observed": max((r["max_matches_observed"] for r in results), default=0),
            "datasets_with_limit_reached_in_sample": [r["dataset_id"] for r in results
                                                      if r["match_limit_reached_any"]],
        },
        "status": "SAMPLED_NOT_FULL_CENSUS",
    }
    tmp = OUT + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    os.replace(tmp, OUT)
    print(json.dumps(out["totals"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
