"""Subprocess worker for deterministic multi-process lock/writer tests."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from support import build_tokenizer, make_documents
from mink_tokenizer.storage import LockContentionError, ShardLock
from mink_tokenizer.streaming import (SourceDocument, TokenShardReader,
                                      TokenShardWriter, encode_documents,
                                      read_shard, recover_shard)


def _docs(count: int, seed: int = 1):
    return make_documents(count, seed=seed, min_size=8, max_size=64)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("lock-hold", "lock-try", "write", "write-crash", "write-crash-seal", "write-slow", "read", "recover", "same-shard-write"))
    parser.add_argument("root", type=Path)
    parser.add_argument("shard")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--hold-seconds", type=float, default=2.0)
    parser.add_argument("--release-file", type=Path)
    parser.add_argument("--start-file", type=Path)
    args = parser.parse_args()
    tokenizer = build_tokenizer()
    if args.action in ("lock-hold", "lock-try"):
        lock = ShardLock(args.root / f".{args.shard}.lock")
        try:
            lock.acquire()
        except LockContentionError:
            print("CONTENDED", flush=True); return 2
        print("LOCKED", flush=True)
        if args.action == "lock-hold":
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                if args.release_file is not None and args.release_file.exists(): break
                time.sleep(0.02)
            if args.hold_seconds and args.release_file is None: time.sleep(args.hold_seconds)
        lock.release()
        print("RELEASED", flush=True); return 0
    if args.start_file is not None:
        deadline = time.monotonic() + 30
        while not args.start_file.exists() and time.monotonic() < deadline: time.sleep(0.01)
    if args.action == "read":
        rows = list(read_shard(args.root, args.shard, tokenizer))
        print(json.dumps({"documents": len(rows)}), flush=True); return 0
    if args.action == "recover":
        try:
            path = recover_shard(args.root, args.shard, tokenizer=tokenizer, reclaim_stale_lock=True)
        except LockContentionError:
            print("CONTENDED", flush=True); return 2
        if path.name == args.shard: TokenShardReader(args.root, args.shard, tokenizer).verify()
        print(path.name, flush=True); return 0
    if args.action == "same-shard-write":
        # Used to prove that a published shard is immutable while readers run.
        try:
            writer = TokenShardWriter(args.root, args.shard, tokenizer)
        except Exception as exc:
            print(type(exc).__name__, flush=True); return 3
        writer.abandon(); print("UNEXPECTED", flush=True); return 0
    failpoint = {"write-crash": "after_commit", "write-crash-seal": "after_seal"}.get(args.action)
    writer = TokenShardWriter(args.root, args.shard, tokenizer, commit_every_documents=5,
                              failpoint=failpoint)
    print("STARTED", flush=True)
    try:
        for index, document in enumerate(_docs(args.count, args.seed)):
            encoded = tokenizer.encode_bytes(document.data)
            writer.write(document, encoded.ids, encoded.offsets)
            if args.action == "write-slow": time.sleep(0.01)
        writer.close()
    except BaseException:
        writer.abandon(); raise
    print("WROTE", flush=True); return 0


if __name__ == "__main__":
    sys.exit(main())
