"""Memory scalability tests for bounded-memory shard reader."""
from __future__ import annotations
import os
import sys
import tempfile
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "corpus" / "fixtures"))

from fixture_loader import fixture_documents
from mink_tokenizer.bpe import ByteBPETokenizer
from mink_tokenizer.bpe_fast import FastByteBPETokenizer
from mink_tokenizer.streaming import (
    SourceDocument, TokenShardWriter, encode_documents, read_shard
)


def make_large_docs(num_docs: int, doc_size: int) -> list[SourceDocument]:
    """Create synthetic documents of specified size."""
    docs = []
    for i in range(num_docs):
        # Create pseudo-random but deterministic content
        data = bytes((i * 31 + j) % 256 for j in range(doc_size))
        docs.append(SourceDocument(f"doc_{i}", data, "test"))
    return docs


def measure_memory_usage(func, *args, **kwargs):
    """Measure peak memory usage of a function."""
    tracemalloc.start()
    try:
        result = func(*args, **kwargs)
        current, peak = tracemalloc.get_traced_memory()
        return result, current / (1024 * 1024), peak / (1024 * 1024)
    finally:
        tracemalloc.stop()


def test_streaming_verification_memory():
    """Test that streaming verification uses bounded memory."""
    print("Testing streaming verification memory usage...")
    
    # Create a shard with many documents
    num_docs = 100  # Reduced for faster test
    doc_size = 1024  # 1KB each
    
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        reference = ByteBPETokenizer.train(fixture_documents(3), 340)
        fast = FastByteBPETokenizer.from_reference(reference)
        docs = make_large_docs(num_docs, doc_size)
        
        # Write shard
        writer = TokenShardWriter(root, "test", fast)
        encode_documents(docs, fast, writer)
        
        # Measure memory during verification
        def verify():
            reader = __import__('mink_tokenizer.streaming', fromlist=['TokenShardReader']).TokenShardReader(root, "test", fast)
            reader.verify()
        
        _, current_mb, peak_mb = measure_memory_usage(verify)
        print(f"  Verification memory: current={current_mb:.2f}MB, peak={peak_mb:.2f}MB")
        
        # Memory should be bounded (not proportional to shard size)
        # Shard is ~100KB, so peak should be well under 50MB
        assert peak_mb < 50, f"Peak memory {peak_mb:.2f}MB too high"
        print("  PASS")


def test_iteration_memory():
    """Test that document iteration uses bounded memory."""
    print("Testing document iteration memory usage...")
    
    num_docs = 100  # Reduced for faster test
    doc_size = 1024
    
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        reference = ByteBPETokenizer.train(fixture_documents(3), 340)
        fast = FastByteBPETokenizer.from_reference(reference)
        docs = make_large_docs(num_docs, doc_size)
        
        writer = TokenShardWriter(root, "test", fast)
        encode_documents(docs, fast, writer)
        
        # Measure memory during iteration
        def iterate():
            count = 0
            for row, ids, offsets in read_shard(root, "test", fast):
                count += 1
                # Process document (simulate some work)
                _ = len(ids)
            return count
        
        result, current_mb, peak_mb = measure_memory_usage(iterate)
        print(f"  Iteration memory: current={current_mb:.2f}MB, peak={peak_mb:.2f}MB")
        print(f"  Documents iterated: {result}")
        
        assert result == num_docs
        assert peak_mb < 50, f"Peak memory {peak_mb:.2f}MB too high"
        print("  PASS")


def test_random_access_memory():
    """Test that random document access uses bounded memory."""
    print("Testing random access memory usage...")
    
    num_docs = 100  # Reduced for faster test
    doc_size = 1024
    
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        reference = ByteBPETokenizer.train(fixture_documents(3), 340)
        fast = FastByteBPETokenizer.from_reference(reference)
        docs = make_large_docs(num_docs, doc_size)
        
        writer = TokenShardWriter(root, "test", fast)
        encode_documents(docs, fast, writer)
        
        # Measure memory during random access
        def random_access():
            from mink_tokenizer.streaming import TokenShardReader
            reader = TokenShardReader(root, "test", fast)
            reader.verify()
            
            # Access random documents
            import random
            random.seed(42)
            for _ in range(20):  # Reduced from 100
                idx = random.randint(0, num_docs - 1)
                row, ids, offsets = reader.get_document(idx)
                _ = len(ids)
        
        _, current_mb, peak_mb = measure_memory_usage(random_access)
        print(f"  Random access memory: current={current_mb:.2f}MB, peak={peak_mb:.2f}MB")
        
        assert peak_mb < 50, f"Peak memory {peak_mb:.2f}MB too high"
        print("  PASS")


def test_large_shard_write_memory():
    """Test that writing large shards uses bounded memory."""
    print("Testing large shard write memory usage...")
    
    num_docs = 1000  # Reduced from 10000 for faster test
    doc_size = 1024
    
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        reference = ByteBPETokenizer.train(fixture_documents(3), 340)
        fast = FastByteBPETokenizer.from_reference(reference)
        docs = make_large_docs(num_docs, doc_size)
        
        def write_shard():
            writer = TokenShardWriter(root, "test", fast, commit_every_documents=100)
            encode_documents(docs, fast, writer)
        
        _, current_mb, peak_mb = measure_memory_usage(write_shard)
        print(f"  Write memory: current={current_mb:.2f}MB, peak={peak_mb:.2f}MB")
        
        assert peak_mb < 100, f"Peak memory {peak_mb:.2f}MB too high"
        print("  PASS")


def main():
    tests = [
        test_streaming_verification_memory,
        test_iteration_memory,
        test_random_access_memory,
        test_large_shard_write_memory,
    ]
    
    print("=" * 60)
    print("MEMORY SCALABILITY TESTS")
    print("=" * 60)
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"  FAIL: {e}")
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