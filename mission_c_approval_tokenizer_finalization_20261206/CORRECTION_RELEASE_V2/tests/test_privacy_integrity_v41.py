"""Integrity tests for the v4.1 detector/scanner.

Covers the defects identified in v4.0: missing/invalid/mismatched SHA-256,
malformed JSON, empty text, Unicode, >200 matches, multiple/conflicting classes,
duplicate hashes, atomic output, checkpoint state, and record reconciliation.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(os.path.dirname(HERE), "scripts")
sys.path.insert(0, SCRIPTS)

import mink_detectors_v41 as det41  # noqa: E402
import scan_privacy_full_v41 as scan41  # noqa: E402


def h(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rec(rid: str, text: str, sha: str | None = None) -> dict:
    return {"rid": rid, "sha256": h(text) if sha is None else sha, "text": text}


class DetectorTests(unittest.TestCase):
    def test_more_than_200_matches_not_truncated(self):
        text = " ".join(f"8.8.8.{i % 250 + 1}" for i in range(250))
        classes, inds, strong, meta = det41.scan_record_ex(text)
        self.assertEqual(meta["match_count"], 250)
        self.assertTrue(meta["match_limit_200_reached"])
        self.assertTrue(meta["classification_complete"])
        self.assertIn("IPV4", classes)

    def test_hard_cap_is_explicit(self):
        text = " ".join("a@b.com" for _ in range(10001))
        classes, inds, strong, meta = det41.scan_record_ex(text)
        self.assertEqual(meta["match_count"], det41.MAX_MATCHES_HARD_CAP)
        self.assertTrue(meta["hard_cap_reached"])
        self.assertFalse(meta["classification_complete"])

    def test_conflicting_classes_choose_severe(self):
        text = "user@example.com jane.doe.personal@gmail.com"
        classes, inds, strong, meta = det41.scan_record_ex(text)
        self.assertEqual(classes["EMAIL"], "PROBABLE_PERSONAL")
        overall, action, _ = det41.record_action(classes)
        self.assertEqual(overall, "PROBABLE_PERSONAL")
        self.assertEqual(action, "QUARANTINE_RECORD")

    def test_multiple_rules(self):
        text = "jane.doe.personal@gmail.com 8.8.4.4"
        classes, inds, strong, meta = det41.scan_record_ex(text)
        self.assertEqual(set(classes), {"EMAIL", "IPV4"})


class ScannerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="mink_v41_test_")
        self.clean = os.path.join(self.tmp, "clean")
        self.parts = os.path.join(self.tmp, "parts")
        self.bench = os.path.join(self.tmp, "bench")
        os.makedirs(self.clean)
        os.makedirs(self.parts)
        os.makedirs(self.bench)
        self.state_path = os.path.join(self.tmp, "state.json")
        self.state = {"completed": {}, "detector_version": det41.DETECTOR_VERSION}
        self.rid = "MINK-TEST-001"
        self.fname = self.rid + ".clean.jsonl.gz"
        self._write_dataset()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_dataset(self):
        clean_text = "The quick brown fox jumps over the lazy dog."
        unicode_text = "Café — 用户 contact jane.doe.personal@gmail.com"
        many = " ".join(f"8.8.8.{i % 250 + 1}" for i in range(250))
        multi = "jane.doe.personal@gmail.com 8.8.4.4"
        strong = "instance_id: org__repo-1\nFAIL_TO_PASS: a\nPASS_TO_PASS: b"
        rows = [
            json.dumps(rec(self.rid, clean_text)),
            json.dumps(rec(self.rid, "missing hash", sha="")),
            json.dumps(rec(self.rid, "invalid hash", sha="zz")),
            "{not valid json",
            json.dumps(rec(self.rid, "")),
            json.dumps(rec("OTHER-DATASET", "rid mismatch text")),
            json.dumps(rec(self.rid, unicode_text)),
            json.dumps(rec(self.rid, many)),
            json.dumps(rec(self.rid, multi)),
            json.dumps(rec(self.rid, strong)),
            json.dumps(rec(self.rid, clean_text)),  # duplicate hash
        ]
        with gzip.open(os.path.join(self.clean, self.fname), "wt", encoding="utf-8") as f:
            for row in rows:
                f.write(row + "\n")

    def test_accounting_and_outputs(self):
        result = scan41.process_dataset(
            self.rid, self.fname, self.clean, self.parts, self.bench,
            self.state, self.state_path)
        self.assertEqual(result["records"], 11)
        self.assertEqual(result["parsed_records"], 10)
        self.assertEqual(result["malformed_json"], 1)
        self.assertEqual(result["sha_missing"], 1)
        self.assertEqual(result["sha_invalid"], 1)
        self.assertEqual(result["duplicate_hashes"], 1)
        self.assertEqual(result["empty_text"], 1)
        self.assertEqual(result["rid_mismatch"], 1)
        self.assertEqual(result["match_limit_200_records"], 1)
        self.assertEqual(result["classification_incomplete_records"], 0)
        self.assertEqual(result["strong_eval_records"], 1)
        self.assertGreater(result["text_bytes"], 0)
        self.assertEqual(result["records"],
                         result["parsed_records"] + result["malformed_json"] + result["blank_lines"])
        self.assertEqual(result["flagged_records"], sum(result["action_counts"].values()))
        self.assertTrue(os.path.exists(os.path.join(self.parts, self.rid + ".csv")))
        self.assertTrue(os.path.exists(os.path.join(self.bench, self.rid + ".csv")))
        self.assertFalse([f for f in os.listdir(self.parts) if f.endswith(".tmp")])
        self.assertFalse([f for f in os.listdir(self.bench) if f.endswith(".tmp")])
        with open(os.path.join(self.parts, self.rid + ".csv"), newline="", encoding="utf-8") as f:
            privacy_rows = list(csv.DictReader(f))
        self.assertTrue(all(r["redacted_output_sha256"] == "" for r in privacy_rows))
        self.assertTrue(all("EMAIL" in r["class_hits"] or "IPV4" in r["class_hits"]
                            for r in privacy_rows))
        with open(os.path.join(self.bench, self.rid + ".csv"), newline="", encoding="utf-8") as f:
            bench_rows = list(csv.DictReader(f))
        self.assertEqual({r["match_strength"] for r in bench_rows}, {"STRONG_EVAL_RECORD"})

    def test_checkpoint_state_roundtrip(self):
        scan41.process_dataset(self.rid, self.fname, self.clean, self.parts, self.bench,
                               self.state, self.state_path)
        loaded = scan41.load_state(self.state_path, det41.DETECTOR_VERSION)
        self.assertIn(self.rid, loaded["completed"])
        self.assertEqual(loaded["completed"][self.rid]["records"], 11)

    def test_empty_dataset(self):
        empty_rid = "MINK-TEST-EMPTY"
        empty_file = empty_rid + ".clean.jsonl.gz"
        with gzip.open(os.path.join(self.clean, empty_file), "wt", encoding="utf-8"):
            pass
        result = scan41.process_dataset(empty_rid, empty_file, self.clean, self.parts,
                                        self.bench, self.state, self.state_path)
        self.assertEqual(result["records"], 0)
        self.assertEqual(result["flagged_records"], 0)
        self.assertEqual(result["malformed_json"], 0)
        self.assertTrue(os.path.exists(os.path.join(self.parts, empty_rid + ".csv")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
