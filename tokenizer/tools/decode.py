from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mink_tokenizer import load_tokenizer

if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("tokenizer"); parser.add_argument("ids_json")
    args = parser.parse_args(); print(load_tokenizer(args.tokenizer).decode(json.loads(args.ids_json)))
