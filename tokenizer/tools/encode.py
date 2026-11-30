from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mink_tokenizer import load_tokenizer

if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("tokenizer"); parser.add_argument("text"); parser.add_argument("--bos", action="store_true"); parser.add_argument("--eos", action="store_true")
    args = parser.parse_args(); result = load_tokenizer(args.tokenizer).encode(args.text, add_bos=args.bos, add_eos=args.eos)
    print(json.dumps({"ids": result.ids, "byte_offsets": result.offsets}))
