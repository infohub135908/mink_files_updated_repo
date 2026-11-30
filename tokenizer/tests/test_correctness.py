from __future__ import annotations
import os, random, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "corpus" / "fixtures"))
from fixture_loader import fixture_documents
from mink_tokenizer import ByteBPETokenizer, ByteUnigramTokenizer, MINKHBTTokenizer, load_tokenizer


def check(tokenizer) -> None:
    samples = [b"", bytes(range(256)), os.urandom(257), "tabs\t spaces  \nemoji 👩🏽‍💻 é <|eos|>".encode("utf-8")]
    rng = random.Random(17)
    samples.extend(bytes(rng.randrange(256) for _ in range(length)) for length in (1, 7, 64, 513))
    for sample in samples:
        encoded = tokenizer.encode_bytes(sample)
        assert tokenizer.decode_bytes(encoded.ids) == sample
        assert all(0 <= token_id < tokenizer.vocab_size for token_id in encoded.ids)
        assert all(0 <= start < end <= len(sample) for start, end in encoded.offsets)
    text = "def very_long_identifier_Δ(x):\n\treturn x + 0xDEADBEEF\n"
    encoded = tokenizer.encode(text)
    assert tokenizer.decode(encoded.ids) == text
    assert tokenizer.encode(text).ids == encoded.ids
    assert not any(token_id in tokenizer.special_tokens.values() for token_id in tokenizer.encode("literal <|eos|>").ids)
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "native_mink_tokenizer.json"; tokenizer.save(path); loaded = load_tokenizer(path)
        assert loaded.tokenizer_hash() == tokenizer.tokenizer_hash()
        assert loaded.encode(text).ids == encoded.ids
    batches = tokenizer.encode_batch([text, ""])
    assert tokenizer.decode_batch([batch.ids for batch in batches]) == [text, ""]


def main() -> None:
    docs = fixture_documents(2)
    for cls in (ByteBPETokenizer, ByteUnigramTokenizer, MINKHBTTokenizer):
        tokenizer = cls.train(docs, 320)
        assert 259 <= tokenizer.vocab_size <= 320
        check(tokenizer)
    print("PASS byte/unicode/code/random round trips, special safety, IDs, offsets, batching, and reload equivalence")


if __name__ == "__main__": main()
