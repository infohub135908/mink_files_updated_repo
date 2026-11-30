"""A.2.5: real multi-process writer contention, lock ownership, and readers."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from support import build_tokenizer, make_documents
from mink_tokenizer.storage import canonical_json_bytes
from mink_tokenizer.streaming import (TokenShardReader, TokenShardWriter,
                                      encode_documents, read_shard, recover_shard)

WORKER = HERE / "concurrency_worker.py"


def start(*args: str) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, str(WORKER), *args], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)


def finish(process: subprocess.Popen, timeout: float = 60) -> tuple[int, str, str]:
    try:
        out, err = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill(); out, err = process.communicate()
        raise AssertionError(f"worker timed out: {process.args}\nstdout={out}\nstderr={err}")
    return process.returncode, out, err


def wait_for_line(process: subprocess.Popen, expected: str, timeout: float = 30) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        line = process.stdout.readline()
        if line.strip() == expected: return
        if line == "" and process.poll() is not None:
            raise AssertionError(f"worker exited before {expected!r}: {process.stderr.read()}")
    raise AssertionError(f"worker did not print {expected!r}")


def test_two_writers_same_shard():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        holder = start("write-slow", str(root), "contended", "--count", "100")
        wait_for_line(holder, "STARTED")
        contender = start("lock-try", str(root), "contended")
        code, out, err = finish(contender)
        assert code == 2 and "CONTENDED" in out, (code, out, err)
        code, out, err = finish(holder)
        assert code == 0 and "WROTE" in out, (code, out, err)
        rows = list(read_shard(root, "contended", build_tokenizer()))
        assert len(rows) == 100


def test_several_processes_same_lock():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp); release = root / "release.flag"
        holder = start("lock-hold", str(root), "lock", "--release-file", str(release))
        wait_for_line(holder, "LOCKED")
        contenders = [start("lock-try", str(root), "lock") for _ in range(6)]
        for contender in contenders:
            code, out, err = finish(contender)
            assert code == 2 and "CONTENDED" in out, (code, out, err)
        release.touch()
        code, out, err = finish(holder)
        assert code == 0 and "RELEASED" in out, (code, out, err)


def test_writer_crash_releases_lock_and_resume_works():
    tokenizer = build_tokenizer(); documents = make_documents(20, seed=1, min_size=8, max_size=64)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        crashed = start("write-crash", str(root), "crash", "--count", "20", "--seed", "1")
        code, out, err = finish(crashed)
        assert code == 86, (code, out, err)
        probe = start("lock-try", str(root), "crash")
        code, out, err = finish(probe)
        assert code == 0 and "LOCKED" in out, (code, out, err)
        recovered = recover_shard(root, "crash", tokenizer=tokenizer, reclaim_stale_lock=True)
        assert recovered.name.endswith(".stage")
        resumed = TokenShardWriter(root, "crash", tokenizer, resume=True)
        try:
            result = encode_documents(documents, tokenizer, resumed)
        finally:
            if not resumed._closed: resumed.abandon()
        assert result["verified_resume_documents"] == 5
        rows = list(read_shard(root, "crash", tokenizer))
        assert len(rows) == 20


def test_concurrent_recovery_is_serialised():
    tokenizer = build_tokenizer()
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        crashed = start("write-crash-seal", str(root), "sealed", "--count", "20")
        code, out, err = finish(crashed)
        assert code == 86, (code, out, err)
        first = start("recover", str(root), "sealed")
        second = start("recover", str(root), "sealed")
        results = [finish(first), finish(second)]
        assert any(code == 0 for code, _, _ in results), results
        for code, out, err in results:
            assert code in (0, 2), (code, out, err)
        reader = TokenShardReader(root, "sealed", tokenizer); reader.verify()
        assert reader.manifest["documents"] == 20


def test_stale_pid_metadata_does_not_block_reuse():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp); path = root / ".stale.lock"
        for pid in (os.getpid(), 999_999):
            payload = {"format": "mink_shard_lock", "version": 1, "pid": pid, "host": socket.gethostname()}
            path.write_bytes(canonical_json_bytes(payload).ljust(512, b" "))
            probe = start("lock-try", str(root), "stale")
            code, out, err = finish(probe)
            assert code == 0 and "LOCKED" in out, (pid, code, out, err)


def test_two_independent_writers():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        first = start("write", str(root), "independent-a", "--count", "30", "--seed", "4")
        second = start("write", str(root), "independent-b", "--count", "30", "--seed", "5")
        for process in (first, second):
            code, out, err = finish(process)
            assert code == 0 and "WROTE" in out, (code, out, err)
        tokenizer = build_tokenizer()
        assert len(list(read_shard(root, "independent-a", tokenizer))) == 30
        assert len(list(read_shard(root, "independent-b", tokenizer))) == 30


def test_readers_and_active_writer_consistency_model():
    tokenizer = build_tokenizer()
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        setup = start("write", str(root), "published", "--count", "30")
        code, out, err = finish(setup); assert code == 0, (code, out, err)
        reader = start("read", str(root), "published")
        writer = start("write", str(root), "other", "--count", "30")
        for process in (reader, writer):
            code, out, err = finish(process); assert code == 0, (code, out, err)
        # A published shard is immutable; a second writer must be rejected even
        # while a reader is active.
        reader = start("read", str(root), "published")
        contender = start("same-shard-write", str(root), "published")
        reader_code, reader_out, reader_err = finish(reader)
        contender_code, contender_out, contender_err = finish(contender)
        assert reader_code == 0, (reader_code, reader_out, reader_err)
        assert contender_code == 3 and "ExistingShardError" in contender_out, (contender_code, contender_out, contender_err)
        assert len(list(read_shard(root, "published", tokenizer))) == 30


def main() -> None:
    tests = [test_two_writers_same_shard, test_several_processes_same_lock,
             test_writer_crash_releases_lock_and_resume_works,
             test_concurrent_recovery_is_serialised,
             test_stale_pid_metadata_does_not_block_reuse,
             test_two_independent_writers,
             test_readers_and_active_writer_consistency_model]
    passed = failed = 0
    for test in tests:
        try:
            test(); passed += 1; print(f"PASS {test.__name__}")
        except Exception as exc:
            failed += 1; print(f"FAIL {test.__name__}: {exc}")
            import traceback; traceback.print_exc()
    print(f"Results: {passed} passed, {failed} failed")
    if failed: sys.exit(1)


if __name__ == "__main__": main()
