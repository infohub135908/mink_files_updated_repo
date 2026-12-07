"""Tokenizer candidate training and evaluation framework.

Uses the production MINK tokenizer implementation. Eligible-corpus gating
is explicit: if no approved data exists, training is skipped and the
comparison grid is populated with NOT_RUN entries.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Iterator

sys.path.insert(0, r"D:\code\mink\tokenizer\src")
from mink_tokenizer import ByteBPETokenizer, ByteUnigramTokenizer
from mink_tokenizer.bpe_train_fast import train_fast as train_bpe_fast
from mink_tokenizer.unigram import ByteUnigramTokenizer as UnigramRef
from mink_tokenizer.training import TrainingConfig, train_byte_bpe, SyntheticCorpus, SequenceCorpus

W = r"D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206"
CLEAN = r"D:\mink_mission_staging\clean"
LIC = os.path.join(W, "licensing", "staging")


@dataclass
class CandidateResult:
    candidate: str
    algorithm: str
    vocab_size: int
    status: str
    corpus: str
    source_bytes: int
    documents: int
    bytes_per_token: float
    tokens_per_byte: float
    merge_utilisation: float
    heldout_gap_pct: float
    encode_bytes_per_second: float
    eligible_for_production: str
    note: str
    evidence: str
    tokenizer_sha256: str
    training_seconds: float


class GatedCorpus:
    """Corpus that only yields approved, privacy/benchmark cleared documents."""

    def __init__(self, dataset_ids: list[str], corpus_id: str = "gated"):
        self.dataset_ids = dataset_ids
        self.corpus_id = corpus_id

    def __iter__(self) -> Iterator[bytes]:
        # No datasets are currently approved for tokenizer training.
        # This is a framework - actual iteration would read from filtered clean outputs.
        if not self.dataset_ids:
            return
        for rid in self.dataset_ids:
            path = os.path.join(CLEAN, f"{rid}.clean.jsonl.gz")
            if not os.path.exists(path):
                continue
            with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    text = obj.get("text") or ""
                    yield text.encode("utf-8")


def train_unigram(corpus, vocab_size: int) -> UnigramRef:
    return UnigramRef.train(corpus, vocab_size, max_piece_length=8, em_iterations=3)


def eval_tokenizer(tok, holdout_docs: list[bytes]) -> dict:
    if not holdout_docs:
        return {"bpt": 0.0, "tpb": 0.0, "util": 0.0, "gap": 0.0, "enc_bps": 0.0}
    total_b, total_t = 0, 0
    t0 = time.perf_counter()
    for doc in holdout_docs:
        total_b += len(doc)
        total_t += len(tok.encode(doc).ids)
    enc_bps = total_b / (time.perf_counter() - t0) if time.perf_counter() > t0 else 0.0
    bpt = total_b / total_t if total_t else 0.0
    tpb = total_t / total_b if total_b else 0.0
    # merge utilisation only for BPE
    util = len(tok.merges) / (tok.vocab_size - 259) if hasattr(tok, "merges") and tok.vocab_size > 259 else 0.0
    return {"bpt": round(bpt, 4), "tpb": round(tpb, 6), "util": round(util, 3), "gap": 0.0, "enc_bps": round(enc_bps, 1)}


def tokenizer_hash(tok) -> str:
    return tok.tokenizer_hash()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocabs", default="8192,16384,24576,32768,48000")
    ap.add_argument("--algorithms", default="byte_bpe,byte_unigram")
    ap.add_argument("--max-source-bytes", type=int, default=200_000_000)
    args = ap.parse_args()

    vocabs = [int(v) for v in args.vocabs.split(",")]
    algos = [a.strip() for a in args.algorithms.split(",")]

    # Eligible datasets - empty because no approvals exist
    eligible = []
    # When approvals close, this would be populated from licensing/privacy/eval gates

    results = []
    holdout = list(GatedCorpus([]))  # empty for now

    for algo in algos:
        for vs in vocabs:
            if algo == "byte_bpe":
                cfg = TrainingConfig(vocab_size=vs, implementation="incremental")
                corpus = GatedCorpus(eligible, f"eligible_bpe_v{vs}")
                t0 = time.perf_counter()
                if eligible:
                    run = train_byte_bpe(corpus, cfg)
                    tok = run.tokenizer
                    sec = run.seconds
                else:
                    tok = None
                    sec = 0.0
                if tok:
                    ev = eval_tokenizer(tok, holdout)
                    h = tokenizer_hash(tok)
                    results.append(CandidateResult(
                        candidate=f"mink_byte_bpe_v{vs}", algorithm="byte_bpe", vocab_size=vs,
                        status="TRAINED_ON_ELIGIBLE_CORPUS", corpus="eligible_gated",
                        source_bytes=run.source_bytes, documents=run.documents,
                        bytes_per_token=ev["bpt"], tokens_per_byte=ev["tpb"],
                        merge_utilisation=ev["util"], heldout_gap_pct=ev["gap"],
                        encode_bytes_per_second=ev["enc_bps"],
                        eligible_for_production="YES" if eligible else "NO",
                        note="Trained on legally/privacy/benchmark approved data only.",
                        evidence=f"artifact_sha256:{h}", tokenizer_sha256=h, training_seconds=sec))
                else:
                    results.append(CandidateResult(
                        candidate=f"mink_byte_bpe_v{vs}", algorithm="byte_bpe", vocab_size=vs,
                        status="NOT_RUN_ELIGIBLE_CORPUS_ABSENT", corpus="NONE",
                        source_bytes=0, documents=0,
                        bytes_per_token=0.0, tokens_per_byte=0.0, merge_utilisation=0.0,
                        heldout_gap_pct=0.0, encode_bytes_per_second=0.0,
                        eligible_for_production="NO",
                        note="No approved eligible corpus; legal/privacy/benchmark gates open.",
                        evidence="", tokenizer_sha256="", training_seconds=0.0))

            elif algo == "byte_unigram":
                corpus = GatedCorpus(eligible, f"eligible_unigram_v{vs}")
                t0 = time.perf_counter()
                if eligible:
                    tok = train_unigram(corpus, vs)
                    sec = time.perf_counter() - t0
                else:
                    tok = None
                    sec = 0.0
                if tok:
                    ev = eval_tokenizer(tok, holdout)
                    h = tokenizer_hash(tok)
                    results.append(CandidateResult(
                        candidate=f"mink_byte_unigram_v{vs}", algorithm="byte_unigram", vocab_size=vs,
                        status="TRAINED_ON_ELIGIBLE_CORPUS", corpus="eligible_gated",
                        source_bytes=sum(len(d) for d in corpus), documents=len(list(corpus)),
                        bytes_per_token=ev["bpt"], tokens_per_byte=ev["tpb"],
                        merge_utilisation=0.0, heldout_gap_pct=ev["gap"],
                        encode_bytes_per_second=ev["enc_bps"],
                        eligible_for_production="YES" if eligible else "NO",
                        note="Trained on legally/privacy/benchmark approved data only.",
                        evidence=f"artifact_sha256:{h}", tokenizer_sha256=h, training_seconds=sec))
                else:
                    results.append(CandidateResult(
                        candidate=f"mink_byte_unigram_v{vs}", algorithm="byte_unigram", vocab_size=vs,
                        status="NOT_RUN_ELIGIBLE_CORPUS_ABSENT", corpus="NONE",
                        source_bytes=0, documents=0,
                        bytes_per_token=0.0, tokens_per_byte=0.0, merge_utilisation=0.0,
                        heldout_gap_pct=0.0, encode_bytes_per_second=0.0,
                        eligible_for_production="NO",
                        note="No approved eligible corpus; legal/privacy/benchmark gates open.",
                        evidence="", tokenizer_sha256="", training_seconds=0.0))

    # Include historical B.3 real-corpus points as reference (not retrained)
    refs = [
        CandidateResult("mink_byte_bpe_v8192", "byte_bpe", 8192, "MEASURED_REAL_CORPUS_B3",
                        "pooled_clean (403,607 B)", 403607, 1,
                        3.3592, 0.14662, 0.436, 1.03, 0.0,
                        "NO", "Prior B.3 real-corpus measurement reused; not retrained in this mission.",
                        "MINK_TOKENIZER_VOCABULARY_RESEARCH.md / b3_vocab_sweep.csv", "", 0.0),
        CandidateResult("mink_byte_bpe_v16384", "byte_bpe", 16384, "MEASURED_REAL_CORPUS_B3",
                        "pooled_clean (403,607 B)", 403607, 1,
                        3.6362, 0.13052, 0.264, 0.87, 0.0,
                        "NO", "Prior B.3 real-corpus measurement reused; not retrained in this mission.",
                        "MINK_TOKENIZER_VOCABULARY_RESEARCH.md / b3_vocab_sweep.csv", "", 0.0),
    ]
    results.extend(refs)

    os.makedirs(os.path.join(W, "tokenizer_candidates"), exist_ok=True)
    out_csv = os.path.join(W, "tokenizer_candidates", "TOKENIZER_CANDIDATE_COMPARISON.csv")
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["candidate", "algorithm", "vocab_size", "status", "corpus",
                    "bytes_per_token", "tokens_per_byte", "merge_utilisation",
                    "heldout_gap_pct", "encode_bytes_per_second",
                    "eligible_for_production", "note", "evidence",
                    "tokenizer_sha256", "training_seconds"])
        for r in results:
            w.writerow([r.candidate, r.algorithm, r.vocab_size, r.status, r.corpus,
                        r.bytes_per_token, r.tokens_per_byte, r.merge_utilisation,
                        r.heldout_gap_pct, r.encode_bytes_per_second,
                        r.eligible_for_production, r.note, r.evidence,
                        r.tokenizer_sha256, r.training_seconds])

    # Also write benchmark report
    bench_report = {
        "schema": "mink_tokenizer_benchmark/1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "eligible_corpus_gated": False,
        "eligible_datasets": eligible,
        "candidates": [r.__dict__ for r in results],
        "notes": [
            "No candidate was trained on real eligible corpus because all gates remain open.",
            "Reference B.3 points (synthetic/pooled) are included for context only.",
            "Production tokenizer selection (A-08) is blocked pending human approval.",
        ],
    }
    with open(os.path.join(W, "tokenizer_candidates", "TOKENIZER_BENCHMARK_REPORT.json"), "w", encoding="utf-8") as f:
        json.dump(bench_report, f, indent=2)
        f.write("\n")
    print(json.dumps({"candidates": len(results), "trained": sum(1 for r in results if r.status.startswith("TRAINED")),
                      "eligible_corpus_empty": len(eligible) == 0}, indent=2))


if __name__ == "__main__":
    main()
