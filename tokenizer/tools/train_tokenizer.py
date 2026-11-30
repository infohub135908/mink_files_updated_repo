"""Train a native tokenizer on the explicitly synthetic MINK fixture corpus."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "corpus" / "fixtures"))
from fixture_loader import fixture_documents, fixture_hash
from mink_tokenizer import ByteBPETokenizer, ByteUnigramTokenizer, MINKHBTTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", choices=("bpe", "unigram", "hbt"), required=True)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--repetitions", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cls = {"bpe": ByteBPETokenizer, "unigram": ByteUnigramTokenizer, "hbt": MINKHBTTokenizer}[args.candidate]
    tokenizer = cls.train(fixture_documents(args.repetitions), args.vocab_size)
    tokenizer.save(args.output)
    print({"candidate": args.candidate, "requested_vocab_size": args.vocab_size, "actual_vocab_size": tokenizer.vocab_size, "fixture_hash": fixture_hash(), "tokenizer_hash": tokenizer.tokenizer_hash(), "output": str(args.output), "corpus_status": "SYNTHETIC_FIXTURE_ONLY"})


if __name__ == "__main__": main()
