from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mink_tokenizer import load_tokenizer

if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("tokenizer"); parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args(); tokenizer = load_tokenizer(args.tokenizer)
    print(json.dumps({"vocab_size": tokenizer.vocab_size, "max_token_id": tokenizer.max_token_id, "hash": tokenizer.tokenizer_hash(), "sample": tokenizer.inspect_vocabulary()[:args.limit]}, indent=2))
