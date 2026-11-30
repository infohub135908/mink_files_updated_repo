"""Document-streaming correctness, shard integrity, and resume regressions."""
from __future__ import annotations
import json, os, random, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "corpus" / "fixtures"))
from fixture_loader import fixture_documents
from mink_tokenizer.bpe import ByteBPETokenizer
from mink_tokenizer.bpe_fast import FastByteBPETokenizer
from mink_tokenizer.streaming import CallbackSink, SourceDocument, TokenShardWriter, encode_documents, read_shard, token_dtype


def tokenizer() -> tuple[ByteBPETokenizer, FastByteBPETokenizer]:
    reference = ByteBPETokenizer.train(fixture_documents(3), 340)
    return reference, FastByteBPETokenizer.from_reference(reference)


def documents() -> list[SourceDocument]:
    rng = random.Random(99)
    payloads = [b"", b"A", b"\x00\xff\r\n\t", "identifier_Δ <|eos|> /srv/mink".encode(), bytes(rng.randrange(256) for _ in range(5000))]
    return [SourceDocument(str(index), value, "synthetic-test") for index, value in enumerate(payloads)]


def main() -> None:
    reference, fast = tokenizer(); docs = documents(); seen = []
    result = encode_documents(docs, fast, CallbackSink(lambda doc, ids, offsets: seen.append((doc, ids, offsets))))
    assert result["processed_documents"] == len(docs)
    for doc, ids, offsets in seen:
        expected = reference.encode_bytes(doc.data)
        direct = fast.encode_bytes(doc.data)
        assert ids == expected.ids == direct.ids and offsets == expected.offsets == direct.offsets and fast.decode_bytes(ids) == doc.data
    learned = next(piece for piece in fast.pieces[256:] if len(piece) > 1)
    assert fast.encode_bytes(learned).ids != fast.encode_bytes(learned[:1]).ids + fast.encode_bytes(learned[1:]).ids, "independent byte splitting unexpectedly preserved BPE IDs"
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        # Test basic write and read
        writer = TokenShardWriter(root, "complete", fast)
        encode_documents(docs, fast, writer)
        rows = list(read_shard(root, "complete", fast))
        assert len(rows) == len(docs)
        for source, (row, ids, offsets) in zip(docs, rows):
            assert fast.decode_bytes(ids) == source.data and len(ids) == len(offsets) == row["token_count"]
        
        # Test resume: write first document, commit, then resume and write rest
        partial = TokenShardWriter(root, "resume", fast)
        first = docs[0]
        encoding = fast.encode_bytes(first.data)
        partial.write(first, encoding.ids, encoding.offsets)
        partial.commit()  # Durable commit of first document
        partial.abandon()   # Abandon without publishing
        
        # Resume and write all documents (first will be verified, rest appended)
        resumed = TokenShardWriter(root, "resume", fast, resume=True)
        encode_documents(docs, fast, resumed)
        resumed_rows = list(read_shard(root, "resume", fast))
        assert [row["document_id"] for row, _, _ in resumed_rows] == [doc.document_id for doc in docs]
        
        # Test truncation detection on published shard
        ids_path = root / "complete" / "ids.bin"
        original = ids_path.read_bytes()
        ids_path.write_bytes(original[:-1])
        try:
            list(read_shard(root, "complete", fast))
        except Exception:
            pass
        else:
            raise AssertionError("truncated shard was accepted")
    assert token_dtype(48_000) == ("uint16_le", 2) and token_dtype(65_536) == ("uint32_le", 4)
    try:
        token_dtype(2**32)
    except ValueError:
        pass
    else:
        raise AssertionError("overflow dtype was accepted")
    print("PASS document streaming parity, atomic shard/resume, truncation detection, and dtype overflow guards")


if __name__ == "__main__": main()