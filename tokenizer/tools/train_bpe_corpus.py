"""Train a native byte-BPE tokenizer from a synthetic or directory corpus.

The command writes a verifiable artifact and prints a JSON summary.  It never
downloads data and never depends on an external tokenizer implementation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "corpus" / "fixtures"))

from mink_tokenizer.training import (DirectoryCorpus, SyntheticCorpus, TrainingConfig,
                                     load_training_artifact, save_training_artifact,
                                     train_byte_bpe)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", choices=("synthetic", "directory"), default="synthetic")
    parser.add_argument("--path", type=Path, help="directory corpus root")
    parser.add_argument("--suffixes", default="", help="comma-separated directory suffixes, e.g. .txt,.bin")
    parser.add_argument("--chunk-bytes", type=int, default=None)
    parser.add_argument("--documents", type=int, default=64)
    parser.add_argument("--doc-bytes", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--implementation", choices=("incremental", "reference"), default="incremental")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--expected-fingerprint", default=None)
    args = parser.parse_args()
    if args.verify_only:
        loaded = load_training_artifact(args.output, expected_corpus_fingerprint=args.expected_fingerprint)
        print(json.dumps({"verified": True, "tokenizer_sha256": loaded.tokenizer.tokenizer_hash(),
                          "vocab_size": loaded.tokenizer.vocab_size,
                          "merges": len(loaded.tokenizer.merges),
                          "training": loaded.training}, sort_keys=True))
        return
    if args.corpus == "synthetic":
        corpus = SyntheticCorpus(document_count=args.documents, document_bytes=args.doc_bytes, seed=args.seed)
    else:
        if args.path is None: raise SystemExit("--path is required for a directory corpus")
        suffixes = tuple(value for value in args.suffixes.split(",") if value) or None
        corpus = DirectoryCorpus(args.path, suffixes=suffixes, chunk_bytes=args.chunk_bytes)
    run = train_byte_bpe(corpus, TrainingConfig(vocab_size=args.vocab_size, implementation=args.implementation))
    save_training_artifact(run, args.output, overwrite=args.overwrite)
    print(json.dumps({"artifact": str(args.output), **run.summary()}, sort_keys=True))


if __name__ == "__main__": main()
