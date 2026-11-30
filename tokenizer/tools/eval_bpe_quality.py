"""Mission B.3 tokenizer quality evaluation harness (synthetic, reproducible)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from mink_tokenizer.bpe import ByteBPETokenizer
from mink_tokenizer.training import SequenceCorpus, train_byte_bpe, TrainingConfig

# Training corpus: varied technical content.
import random as _r
_r.seed(20261201)
_WORDS = [b"alpha",b"beta",b"gamma",b"delta",b"system",b"memory",b"process",b"token",b"model",
          b"network",b"buffer",b"kernel",b"thread",b"packet",b"security",b"protocol",b"function",
          b"register",b"compile",b"debug",b"return",b"struct",b"pointer",b"alloc",b"free",
          b"stack",b"heap",b"cache",b"vector",b"matrix",b"gradient",b"tensor",b"layer",
          b"async",b"await",b"promise",b"fetch",b"response",b"request",b"handler",b"route"]
def _gen_doc(i):
    rng = _r.Random(i * 9973 + 1)
    parts = []
    size = 0
    target = 2048
    while size < target:
        w = _WORDS[rng.randrange(len(_WORDS))]
        p = _r.choice([b" ", b", ", b". ", b"\n", b"(", b")", b"->", b"::", b"=", b";"])
        piece = w + p
        parts.append(piece); size += len(piece)
    return b"".join(parts)[:target]
TRAIN_DOCS = [_gen_doc(i) for i in range(400)]

# Held-out evaluation corpus (different content, no overlap with train).
EVAL_DOCS = [
    b"async function fetchUser(id) {\n  const res = await fetch(`/api/users/${id}`);\n  return res.json();\n}\n",
    b"docker run --rm -it -v /data:/data python:3.11 python script.py\n",
    b"nasm -f elf64 hello.asm -o hello.o && ld hello.o -o hello\n",
    b"body { font-family: sans-serif; color: #333; }\n",
    b"panic: runtime error: index out of range [5] with length 3\n",
    b"FileNotFoundError: [Errno 2] No such file or directory: 'config.yaml'\n",
    b"gradient descent: theta = theta - alpha * dJ/dtheta\n",
    b"curl -X POST https://api.example.com/v2/login -H 'Content-Type: application/json'\n",
]


def tokens_per_byte(tok, docs):
    toks = 0; bytes_ = 0
    for d in docs:
        toks += len(tok.encode_bytes(d).ids)
        bytes_ += len(d)
    return toks / bytes_ if bytes_ else 0.0


def vocab_utilization(tok):
    used = set()
    for d in EVAL_DOCS:
        for tid in tok.encode_bytes(d).ids:
            used.add(tid)
    return len(used), tok.vocab_size


def main():
    vocab_sizes = [512, 1024, 2048, 4096]
    train_corpus = SequenceCorpus(TRAIN_DOCS, corpus_id="b3-train")
    rows = []
    for vs in vocab_sizes:
        try:
            run = train_byte_bpe(train_corpus, TrainingConfig(vocab_size=vs, implementation="incremental"))
        except Exception as e:
            print(f"vs={vs} failed: {e}")
            continue
        tok = run.tokenizer
        tpb = tokens_per_byte(tok, EVAL_DOCS)
        used, total = vocab_utilization(tok)
        rows.append({
            "vocab_size": vs, "achieved_vocab": tok.vocab_size, "merges": len(tok.merges),
            "tokens_per_byte": round(tpb, 6), "bytes_per_token": round(1.0 / tpb, 4) if tpb else 0,
            "vocab_used_on_eval": used, "vocab_utilization_pct": round(100.0 * used / total, 2),
            "tokenizer_sha256": tok.tokenizer_hash(),
        })
        print(json.dumps(rows[-1]))
    out = ROOT / "benchmarks" / "mission_b3" / "QUALITY_RESULTS.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    import csv
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"WROTE {out}")


if __name__ == "__main__":
    main()
