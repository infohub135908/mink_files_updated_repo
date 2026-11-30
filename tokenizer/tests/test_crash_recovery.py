import os
import sys
import tempfile
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "corpus" / "fixtures"))

from fixture_loader import fixture_documents
from mink_tokenizer.bpe import ByteBPETokenizer
from mink_tokenizer.bpe_fast import FastByteBPETokenizer
from mink_tokenizer.streaming import (
    SourceDocument, TokenShardWriter, encode_documents, read_shard, recover_shard
)

# This historical script calls test_failpoint with explicit arguments from its
# own main(); the pytest-compatible coverage lives in test_recovery_failpoints.py.
__test__ = False


def make_docs(n: int = 5) -> list[SourceDocument]:
    docs = []
    for i in range(n):
        data = f"document_{i}_with_some_content_xyz".encode()
        docs.append(SourceDocument(str(i), data, "test"))
    return docs


def write_shard_with_failpoint(root: Path, shard_id: str, tokenizer, docs: list[SourceDocument], failpoint: str, offset_mode: str = "derived"):
    """Write a shard and trigger os._exit at the specified failpoint."""
    env = os.environ.copy()
    env["FAILPOINT"] = failpoint
    env["SHARD_ROOT"] = str(root)
    env["SHARD_ID"] = shard_id
    env["DOCS"] = str(len(docs))
    env["OFFSET_MODE"] = offset_mode
    
    script = f'''
import os, sys
from pathlib import Path
sys.path.insert(0, r"{ROOT / "src"}")
sys.path.insert(0, r"{ROOT / "corpus" / "fixtures"}")

from fixture_loader import fixture_documents
from mink_tokenizer.bpe import ByteBPETokenizer
from mink_tokenizer.bpe_fast import FastByteBPETokenizer
from mink_tokenizer.streaming import SourceDocument, TokenShardWriter, encode_documents

# Recreate tokenizer
reference = ByteBPETokenizer.train(fixture_documents(3), 340)
fast = FastByteBPETokenizer.from_reference(reference)

# Recreate docs
docs_list = []
for i in range({len(docs)}):
    data = f"document_{{i}}_with_some_content_xyz".encode()
    docs_list.append(SourceDocument(str(i), data, "test"))

failpoint = os.environ.get("FAILPOINT")
offset_mode = os.environ.get("OFFSET_MODE", "derived")
root = Path(os.environ.get("SHARD_ROOT"))
shard_id = os.environ.get("SHARD_ID")

writer = TokenShardWriter(root, shard_id, fast, offset_mode=offset_mode, failpoint=failpoint)
encode_documents(docs_list, fast, writer)
'''
    
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=30
    )
    return result.returncode, result.stdout, result.stderr


def test_failpoint(failpoint: str, description: str):
    """Test a specific failpoint."""
    print(f"Testing failpoint: {failpoint} ({description})")
    
    # Use stored offset mode for after_offsets failpoint
    offset_mode = "stored" if failpoint == "after_offsets" else "derived"
    
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        reference = ByteBPETokenizer.train(fixture_documents(3), 340)
        fast = FastByteBPETokenizer.from_reference(reference)
        docs = make_docs(5)
        
        # Write with failpoint
        returncode, stdout, stderr = write_shard_with_failpoint(root, "test", fast, docs, failpoint, offset_mode)
        
        # Process should have exited with code 86 (our failpoint exit code)
        if returncode != 86:
            print(f"  FAIL: Expected exit code 86, got {returncode}")
            if stderr:
                print(f"  stderr: {stderr[:200]}")
            return False
        
        # Check lock file
        lock_path = root / ".test.lock"
        if lock_path.exists():
            with open(lock_path) as f:
                print(f"  Lock file content: {f.read()}")
        else:
            print(f"  No lock file found")
        
        # Recover - remove stale lock file first (PID reuse can cause false positives)
        if lock_path.exists():
            lock_path.unlink()
        
        # Recover with stale lock reclaim
        try:
            recovered_path = recover_shard(root, "test", tokenizer=fast, reclaim_stale_lock=True)
            print(f"  Recovered to: {recovered_path.name}")
        except Exception as e:
            print(f"  FAIL: Recovery failed: {e}")
            import traceback
            traceback.print_exc()
            return False
        
        # Verify - check if recovered to stage or published
        if recovered_path.name.endswith(".stage"):
            # Verify stage directory directly
            from mink_tokenizer.streaming import TokenShardReader, _small_json
            from mink_tokenizer.storage import hash_file_streaming, sha256_bytes, canonical_json_bytes
            import json
            
            stage_path = recovered_path
            config = _small_json(stage_path / "stage.json")
            # Load commits to get committed state
            from mink_tokenizer.streaming import _load_commits
            state = _load_commits(stage_path, config, repair_tail=True)
            
            # Verify index matches committed state
            width = 2 if config["token_dtype"] == "uint16_le" else 4
            from mink_tokenizer.streaming import _validate_index
            _validate_index(stage_path, state, width, config["offset_mode"])
            
            # Verify file lengths
            if (stage_path / "ids.bin").stat().st_size != state["ids_bytes"]:
                raise Exception("ids.bin length mismatch")
            if (stage_path / "index.jsonl").stat().st_size != state["index_bytes"]:
                raise Exception("index.jsonl length mismatch")
            if config["offset_mode"] == "stored" and (stage_path / "offsets.bin").stat().st_size != state["offsets_bytes"]:
                raise Exception("offsets.bin length mismatch")
            
            count = state["documents"]
            # For early failpoints, fewer documents may be committed (correct behavior)
            if count > len(docs):
                print(f"  FAIL: Recovered {count} docs, expected at most {len(docs)}")
                return False
            print(f"  Stage verified OK ({count} committed docs)")
        else:
            # Verify published shard
            rows = list(read_shard(root, "test", fast))
            count = len(rows)
            if count != len(docs):
                print(f"  FAIL: Expected {len(docs)} docs, got {count}")
                return False
        
        print(f"  PASS: Recovered {count} documents")
        return True


def main():
    failpoints = [
        ("after_ids", "After writing token IDs"),
        ("after_offsets", "After writing offsets"),
        ("after_index", "After writing index entry"),
        ("before_data_sync", "Before data fsync"),
        ("after_data_sync", "After data fsync"),
        ("during_commit", "During commit log write"),
        ("after_commit", "After commit log fsync"),
        ("during_manifest", "During manifest write"),
        ("after_manifest", "After manifest write"),
        ("during_seal", "During seal write"),
        ("after_seal", "After seal write"),
        ("before_publish", "Before directory publish"),
        ("after_publish", "After directory publish"),
    ]
    
    print("=" * 60)
    print("CRASH RECOVERY FAULT INJECTION TESTS")
    print("=" * 60)
    
    passed = 0
    failed = 0
    
    for failpoint, desc in failpoints:
        try:
            if test_failpoint(failpoint, desc):
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
        print()
    
    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()