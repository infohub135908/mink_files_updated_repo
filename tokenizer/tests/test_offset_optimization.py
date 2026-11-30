"""Offset storage optimization tests - verify derived offsets match stored offsets."""
from __future__ import annotations
import tempfile
import sys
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


def make_docs() -> list[SourceDocument]:
    return [
        SourceDocument("doc0", b"", "test"),
        SourceDocument("doc1", b"A", "test"),
        SourceDocument("doc2", b"hello world", "test"),
        SourceDocument("doc3", b"", "test"),
        SourceDocument("doc4", bytes(range(256)), "test"),
        SourceDocument("doc5", "identifier_Δ <|eos|> /srv/mink".encode(), "test"),
        SourceDocument("doc6", b"x" * 1000, "test"),
    ]


def test_derived_vs_stored_offsets():
    """Test that derived offsets exactly match stored offsets."""
    print("Testing derived vs stored offset parity...")
    
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        reference = ByteBPETokenizer.train(fixture_documents(3), 340)
        fast = FastByteBPETokenizer.from_reference(reference)
        docs = make_docs()
        
        # Write with stored offsets
        writer_stored = TokenShardWriter(root, "stored", fast, offset_mode="stored")
        encode_documents(docs, fast, writer_stored)
        
        # Write with derived offsets
        writer_derived = TokenShardWriter(root, "derived", fast, offset_mode="derived")
        encode_documents(docs, fast, writer_derived)
        
        # Read both and compare
        rows_stored = list(read_shard(root, "stored", fast))
        rows_derived = list(read_shard(root, "derived", fast))
        
        assert len(rows_stored) == len(rows_derived) == len(docs)
        
        for i, ((row_s, ids_s, offs_s), (row_d, ids_d, offs_d)) in enumerate(zip(rows_stored, rows_derived)):
            assert ids_s == ids_d, f"Token IDs differ for doc {i}"
            assert offs_s == offs_d, f"Offsets differ for doc {i}: stored={offs_s}, derived={offs_d}"
            assert fast.decode_bytes(ids_s) == docs[i].data, f"Decoding failed for doc {i}"
        
        # Check file sizes
        stored_ids_size = (root / "stored" / "ids.bin").stat().st_size
        stored_offsets_size = (root / "stored" / "offsets.bin").stat().st_size
        derived_ids_size = (root / "derived" / "ids.bin").stat().st_size
        
        print(f"  Stored: ids={stored_ids_size} bytes, offsets={stored_offsets_size} bytes")
        print(f"  Derived: ids={derived_ids_size} bytes, offsets=0 bytes (not stored)")
        print(f"  Storage savings: {stored_offsets_size} bytes ({stored_offsets_size / (stored_ids_size + stored_offsets_size) * 100:.1f}% of total)")
        
        assert stored_ids_size == derived_ids_size
        assert stored_offsets_size > 0
        print("  PASS")


def test_special_token_offsets():
    """Test that special tokens work with stored offset mode."""
    print("Testing special token offsets (stored mode)...")
    
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        reference = ByteBPETokenizer.train(fixture_documents(3), 340)
        fast = FastByteBPETokenizer.from_reference(reference)
        
        # Document with BOS/EOS - use stored offset mode
        doc = SourceDocument("doc0", b"hello", "test")
        encoded = fast.encode("hello", add_bos=True, add_eos=True)
        
        writer = TokenShardWriter(root, "test", fast, offset_mode="stored")
        writer.write(doc, encoded.ids, encoded.offsets)
        writer.close()
        
        rows = list(read_shard(root, "test", fast))
        assert len(rows) == 1
        _, ids, offsets = rows[0]
        
        # First token should be BOS (id=1) with offset (-1, -1)
        assert ids[0] == 1  # BOS
        assert offsets[0] == (-1, -1)
        
        # Last token should be EOS (id=2) with offset (-1, -1)
        assert ids[-1] == 2  # EOS
        assert offsets[-1] == (-1, -1)
        
        # Middle tokens should have valid offsets
        for start, end in offsets[1:-1]:
            assert 0 <= start < end <= len(b"hello")
        
        print("  PASS")


def test_empty_document_offsets():
    """Test that empty documents have empty offset lists."""
    print("Testing empty document offsets...")
    
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        reference = ByteBPETokenizer.train(fixture_documents(3), 340)
        fast = FastByteBPETokenizer.from_reference(reference)
        
        doc = SourceDocument("doc0", b"", "test")
        encoded = fast.encode_bytes(b"")
        
        writer = TokenShardWriter(root, "test", fast, offset_mode="derived")
        writer.write(doc, encoded.ids, encoded.offsets)
        writer.close()
        
        rows = list(read_shard(root, "test", fast))
        assert len(rows) == 1
        _, ids, offsets = rows[0]
        
        assert ids == []
        assert offsets == []
        print("  PASS")


def test_offset_roundtrip():
    """Test that encoding with derived offsets can be decoded correctly."""
    print("Testing offset roundtrip...")
    
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        reference = ByteBPETokenizer.train(fixture_documents(3), 340)
        fast = FastByteBPETokenizer.from_reference(reference)
        docs = make_docs()
        
        writer = TokenShardWriter(root, "test", fast, offset_mode="derived")
        encode_documents(docs, fast, writer)
        
        for doc, (row, ids, offsets) in zip(docs, read_shard(root, "test", fast)):
            # Verify offsets match tokenizer's encode
            encoded = fast.encode_bytes(doc.data)
            assert ids == encoded.ids
            assert offsets == encoded.offsets
            
            # Verify byte reconstruction
            decoded = fast.decode_bytes(ids)
            assert decoded == doc.data, f"Decoding failed for {doc.document_id}"
            
            # Verify offset spans match decoded bytes
            for (start, end), token_id in zip(offsets, ids):
                if token_id in (0, 1, 2):  # Special tokens
                    assert start == -1 and end == -1
                else:
                    assert 0 <= start < end <= len(doc.data)
                    piece = fast.pieces[token_id - 3]  # BYTE_OFFSET = 3
                    assert doc.data[start:end] == piece
        
        print("  PASS")


def main():
    tests = [
        test_derived_vs_stored_offsets,
        test_special_token_offsets,
        test_empty_document_offsets,
        test_offset_roundtrip,
    ]
    
    print("=" * 60)
    print("OFFSET STORAGE OPTIMIZATION TESTS")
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