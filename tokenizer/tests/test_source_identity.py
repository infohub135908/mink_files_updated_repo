"""Source identity and resume verification tests."""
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
    SourceDocument, TokenShardWriter, encode_documents, read_shard, recover_shard
)
from mink_tokenizer.storage import SourceMismatchError


def make_docs() -> list[SourceDocument]:
    return [
        SourceDocument("doc0", b"first document content", "test"),
        SourceDocument("doc1", b"second document content", "test"),
        SourceDocument("doc2", b"third document content", "test"),
    ]


def test_resume_correct_prefix():
    """Test that resume works with correct source prefix."""
    print("Testing resume with correct source prefix...")
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        reference = ByteBPETokenizer.train(fixture_documents(3), 340)
        fast = FastByteBPETokenizer.from_reference(reference)
        docs = make_docs()
        
        # Write first 2 documents using writer directly (no auto-close)
        writer = TokenShardWriter(root, "test", fast)
        try:
            for doc in docs[:2]:
                encoded = fast.encode_bytes(doc.data)
                writer.write(doc, encoded.ids, encoded.offsets)
            writer.commit()
        finally:
            writer.abandon()
        
        # Resume and write all 3 (first 2 should be verified, 3rd appended)
        resumed = TokenShardWriter(root, "test", fast, resume=True)
        try:
            encode_documents(docs, fast, resumed)
        finally:
            # encode_documents calls close(), but if it fails we need to clean up
            pass
        
        rows = list(read_shard(root, "test", fast))
        assert len(rows) == 3
        assert [r[0]["document_id"] for r in rows] == ["doc0", "doc1", "doc2"]
        print("  PASS")
        return True


def test_resume_changed_first_doc():
    """Test that resume fails when first document is changed."""
    print("Testing resume with changed first document...")
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        reference = ByteBPETokenizer.train(fixture_documents(3), 340)
        fast = FastByteBPETokenizer.from_reference(reference)
        docs = make_docs()
        
        # Write first 2 documents
        writer = TokenShardWriter(root, "test", fast)
        try:
            for doc in docs[:2]:
                encoded = fast.encode_bytes(doc.data)
                writer.write(doc, encoded.ids, encoded.offsets)
            writer.commit()
        finally:
            writer.abandon()
        
        # Try to resume with different first document
        changed_docs = [SourceDocument("doc0", b"CHANGED first document", "test")] + docs[1:]
        resumed = TokenShardWriter(root, "test", fast, resume=True)
        try:
            encode_documents(changed_docs, fast, resumed)
            print("  FAIL: Should have raised SourceMismatchError")
            return False
        except SourceMismatchError:
            print("  PASS")
            return True
        except Exception as e:
            print(f"  FAIL: Wrong exception: {e}")
            return False
        finally:
            resumed.abandon()


def test_resume_changed_middle_doc():
    """Test that resume fails when middle document is changed."""
    print("Testing resume with changed middle document...")
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        reference = ByteBPETokenizer.train(fixture_documents(3), 340)
        fast = FastByteBPETokenizer.from_reference(reference)
        docs = make_docs()
        
        # Write first 2 documents
        writer = TokenShardWriter(root, "test", fast)
        try:
            for doc in docs[:2]:
                encoded = fast.encode_bytes(doc.data)
                writer.write(doc, encoded.ids, encoded.offsets)
            writer.commit()
        finally:
            writer.abandon()
        
        # Try to resume with different second document
        changed_docs = [docs[0], SourceDocument("doc1", b"CHANGED second document", "test"), docs[2]]
        resumed = TokenShardWriter(root, "test", fast, resume=True)
        try:
            encode_documents(changed_docs, fast, resumed)
            print("  FAIL: Should have raised SourceMismatchError")
            return False
        except SourceMismatchError:
            print("  PASS")
            return True
        except Exception as e:
            print(f"  FAIL: Wrong exception: {e}")
            return False
        finally:
            resumed.abandon()


def test_resume_reordered_docs():
    """Test that resume fails when documents are reordered."""
    print("Testing resume with reordered documents...")
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        reference = ByteBPETokenizer.train(fixture_documents(3), 340)
        fast = FastByteBPETokenizer.from_reference(reference)
        docs = make_docs()
        
        # Write first 2 documents
        writer = TokenShardWriter(root, "test", fast)
        try:
            for doc in docs[:2]:
                encoded = fast.encode_bytes(doc.data)
                writer.write(doc, encoded.ids, encoded.offsets)
            writer.commit()
        finally:
            writer.abandon()
        
        # Try to resume with reordered documents (doc1 first, then doc0)
        reordered = [docs[1], docs[0], docs[2]]
        resumed = TokenShardWriter(root, "test", fast, resume=True)
        try:
            encode_documents(reordered, fast, resumed)
            print("  FAIL: Should have raised SourceMismatchError")
            return False
        except SourceMismatchError:
            print("  PASS")
            return True
        except Exception as e:
            print(f"  FAIL: Wrong exception: {e}")
            return False
        finally:
            resumed.abandon()


def test_resume_duplicate_id():
    """Test that duplicate document IDs are rejected."""
    print("Testing duplicate document ID rejection...")
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        reference = ByteBPETokenizer.train(fixture_documents(3), 340)
        fast = FastByteBPETokenizer.from_reference(reference)
        docs = make_docs()
        
        # Write first document
        writer = TokenShardWriter(root, "test", fast)
        try:
            encoded = fast.encode_bytes(docs[0].data)
            writer.write(docs[0], encoded.ids, encoded.offsets)
            writer.commit()
        finally:
            writer.abandon()
        
        # Try to write another document with same ID
        dup_doc = SourceDocument("doc0", b"different content", "test")
        resumed = TokenShardWriter(root, "test", fast, resume=True)
        try:
            encoded = fast.encode_bytes(dup_doc.data)
            resumed.write(dup_doc, encoded.ids, encoded.offsets)
            print("  FAIL: Should have raised SourceMismatchError")
            return False
        except SourceMismatchError:
            print("  PASS")
            return True
        except Exception as e:
            print(f"  FAIL: Wrong exception: {e}")
            return False
        finally:
            resumed.abandon()


def test_resume_different_tokenizer():
    """Test that resume fails with different tokenizer."""
    print("Testing resume with different tokenizer...")
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        reference = ByteBPETokenizer.train(fixture_documents(3), 340)
        fast = FastByteBPETokenizer.from_reference(reference)
        docs = make_docs()
        
        # Write first document
        writer = TokenShardWriter(root, "test", fast)
        try:
            encoded = fast.encode_bytes(docs[0].data)
            writer.write(docs[0], encoded.ids, encoded.offsets)
            writer.commit()
        finally:
            writer.abandon()
        
        # Create a different tokenizer (different vocab)
        reference2 = ByteBPETokenizer.train(fixture_documents(3), 400)
        fast2 = FastByteBPETokenizer.from_reference(reference2)
        
        # Try to resume with different tokenizer - should fail config check during init
        try:
            resumed = TokenShardWriter(root, "test", fast2, resume=True)
            # If init succeeds, try encode_documents (should also fail)
            encode_documents(docs, fast2, resumed)
            print("  FAIL: Should have raised SourceMismatchError")
            return False
        except SourceMismatchError:
            print("  PASS")
            return True
        except Exception as e:
            # Config mismatch is also acceptable - it's a source mismatch at config level
            if "configuration does not match" in str(e):
                print("  PASS (config mismatch)")
                return True
            print(f"  FAIL: Wrong exception: {e}")
            return False


def test_resume_wrong_committed_count():
    """Test that resume fails when source ends before committed prefix."""
    print("Testing resume with truncated source...")
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        reference = ByteBPETokenizer.train(fixture_documents(3), 340)
        fast = FastByteBPETokenizer.from_reference(reference)
        docs = make_docs()
        
        # Write 2 documents
        writer = TokenShardWriter(root, "test", fast)
        try:
            for doc in docs[:2]:
                encoded = fast.encode_bytes(doc.data)
                writer.write(doc, encoded.ids, encoded.offsets)
            writer.commit()
        finally:
            writer.abandon()
        
        # Resume but only provide 1 document (less than committed)
        resumed = TokenShardWriter(root, "test", fast, resume=True)
        try:
            encode_documents(docs[:1], fast, resumed)
            print("  FAIL: Should have raised SourceMismatchError")
            return False
        except SourceMismatchError:
            print("  PASS")
            return True
        except Exception as e:
            print(f"  FAIL: Wrong exception: {e}")
            return False
        finally:
            resumed.abandon()


def main():
    tests = [
        test_resume_correct_prefix,
        test_resume_changed_first_doc,
        test_resume_changed_middle_doc,
        test_resume_reordered_docs,
        test_resume_duplicate_id,
        test_resume_different_tokenizer,
        test_resume_wrong_committed_count,
    ]
    
    print("=" * 60)
    print("SOURCE IDENTITY AND RESUME VERIFICATION TESTS")
    print("=" * 60)
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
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