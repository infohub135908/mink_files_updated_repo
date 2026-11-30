"""Differential tests between preserved references and optimized paths."""
from __future__ import annotations
import random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "corpus" / "fixtures"))
from fixture_loader import fixture_documents
from mink_tokenizer.bpe import ByteBPETokenizer
from mink_tokenizer.bpe_fast import FastByteBPETokenizer
from mink_tokenizer.bpe_train_fast import IncrementalBPETrainer, train_fast
from mink_tokenizer.unigram import ByteUnigramTokenizer
from mink_tokenizer.unigram_fast import FastByteUnigramTokenizer


def main() -> None:
    docs = fixture_documents(2) + [b"A" * 97, b"abababababab", b"\x00\xff\x00\xff"]
    reference = ByteBPETokenizer.train(docs, 340); fast_trained = train_fast(ByteBPETokenizer, docs, 340)
    assert reference.pieces == fast_trained.pieces and reference.merges == fast_trained.merges
    trainer = IncrementalBPETrainer(ByteBPETokenizer, [b"AAAAAA", b"ABABAB", b""], {"general": 1.0})
    pieces = [bytes((index,)) for index in range(256)]; trainer._initialize(pieces)
    for _ in range(4):
        pair = trainer._best(pieces)
        if pair is None: break
        result = 3 + len(pieces); pieces.append(pieces[pair[0] - 3] + pieces[pair[1] - 3]); trainer._merge_pair(pair, result, pieces)
        assert trainer.counts == trainer.recomputed_counts()
    fast = FastByteBPETokenizer.from_reference(reference)
    rng = random.Random(813)
    samples = [b"", b"A", b"AAAAAA", b"abababab", bytes(range(256))] + [bytes(rng.randrange(256) for _ in range(rng.randrange(1, 300))) for _ in range(1000)]
    for sample in samples:
        left, right = reference.encode_bytes(sample), fast.encode_bytes(sample)
        assert left == right and fast.decode_bytes(right.ids) == sample
    uni = ByteUnigramTokenizer.train(docs, 340); fast_uni = FastByteUnigramTokenizer.from_reference(uni)
    for sample in samples:
        assert uni.encode_bytes(sample) == fast_uni.encode_bytes(sample)
    print("PASS 1,005 BPE encoder differentials, incremental training equivalence, and Unigram trie/Viterbi equivalence")


if __name__ == "__main__": main()
