"""Mission B.1 exactness, determinism, and adversarial BPE tests."""
from __future__ import annotations

import os
import random
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from support import build_tokenizer

SRC = HERE.parent / "src"
sys.path.insert(0, str(SRC))
from mink_tokenizer.bpe import ByteBPETokenizer
from mink_tokenizer.bpe_train_fast import IncrementalBPETrainer
from mink_tokenizer.bpe_train_compact import CompactIncrementalBPETrainer, WeightedUnitBPETrainer
from mink_tokenizer.bpe_train_packed import PackedBPETrainer
from mink_tokenizer.training import train_byte_bpe, TrainingConfig, SequenceCorpus

VOCAB = 300


def _merges(docs, cls, vs=VOCAB, dw=None):
    if cls is ByteBPETokenizer:
        return ByteBPETokenizer.train(iter(docs), vs, domain_weights=dw).merges
    return cls(ByteBPETokenizer, iter(docs), dw).train(vs).merges


def test_reference_incremental_compact_weighted_agree():
    docs = [b"the quick brown fox jumps over the lazy dog " * 20,
            b"def foo(x): return x + 1\n" * 30,
            bytes(range(256)) * 3]
    r = _merges(docs, ByteBPETokenizer)
    for cls in (IncrementalBPETrainer, CompactIncrementalBPETrainer, WeightedUnitBPETrainer, PackedBPETrainer):
        assert _merges(docs, cls) == r, cls.__name__


def test_domain_weights_agree():
    docs = [b"abc " * 50, b"def " * 30]
    dw = {"general": 1.0, "code": 2.0}
    # reference path uses _training_segments -> general only, so use general weights
    dw = {"general": 2.0}
    r = ByteBPETokenizer.train(iter(docs), 280, domain_weights=dw).merges
    for cls in (IncrementalBPETrainer, CompactIncrementalBPETrainer, WeightedUnitBPETrainer, PackedBPETrainer):
        assert cls(ByteBPETokenizer, iter(docs), dw).train(280).merges == r


def test_repeated_documents_weighted_exact():
    single = [b"hello world " * 100]
    triple = [b"hello world " * 100] * 3
    r_single = ByteBPETokenizer.train(iter(single), 270).merges
    # scaling: triple should produce same merge *sequence* (counts scaled, same order)
    r_triple = ByteBPETokenizer.train(iter(triple), 270).merges
    assert r_single == r_triple


def test_self_overlapping():
    docs = [b"aaaaaa" * 10]
    r = ByteBPETokenizer.train(iter(docs), 265).merges
    for cls in (IncrementalBPETrainer, CompactIncrementalBPETrainer, WeightedUnitBPETrainer, PackedBPETrainer):
        assert cls(ByteBPETokenizer, iter(docs), None).train(265).merges == r


def test_all_byte_values():
    docs = [bytes(range(256)) * 4]
    r = ByteBPETokenizer.train(iter(docs), 290).merges
    for cls in (IncrementalBPETrainer, CompactIncrementalBPETrainer, WeightedUnitBPETrainer, PackedBPETrainer):
        assert cls(ByteBPETokenizer, iter(docs), None).train(290).merges == r


def test_empty_and_one_byte_docs():
    docs = [b"", b"a", b"", b"bb", b""]
    r = ByteBPETokenizer.train(iter(docs), 262).merges
    for cls in (IncrementalBPETrainer, CompactIncrementalBPETrainer, WeightedUnitBPETrainer, PackedBPETrainer):
        assert cls(ByteBPETokenizer, iter(docs), None).train(262).merges == r


def test_periodic_and_fibonacci():
    fib = b""
    a, b = b"a", b"b"
    for _ in range(12):
        fib = a + b; a, b = b, fib
    docs = [fib, (b"ab" * 500), (b"abc" * 300)]
    r = ByteBPETokenizer.train(iter(docs), 275).merges
    for cls in (IncrementalBPETrainer, CompactIncrementalBPETrainer, WeightedUnitBPETrainer, PackedBPETrainer):
        assert cls(ByteBPETokenizer, iter(docs), None).train(275).merges == r


def test_hash_seed_determinism():
    docs = [b"determinism check " * 100]
    import subprocess, sys
    # run training in subprocess with different PYTHONHASHSEED
    code = '''
import sys; sys.path.insert(0, "SRC")
from mink_tokenizer.bpe import ByteBPETokenizer
docs=[b"determinism check " * 100]
print(ByteBPETokenizer.train(iter(docs), 270).merges[-3:])
'''
    import os
    res = set()
    for seed in ("0", "1", "42"):
        env = dict(os.environ); env["PYTHONHASHSEED"] = seed
        env["PYTHONPATH"] = str(SRC)
        out = subprocess.run([sys.executable, "-c", code.replace("SRC", str(SRC).replace(chr(92),"/"))], capture_output=True, text=True, env=env)
        res.add(out.stdout.strip())
    assert len(res) == 1, res


def test_vocabulary_exhaustion():
    docs = [b"ab" * 5]  # very few distinct pairs
    tok = ByteBPETokenizer.train(iter(docs), 10000)
    # should stop early
    assert tok.vocab_size < 10000
    assert tok.vocab_size >= 259


def test_artifact_roundtrip_deterministic_hash():
    import hashlib
    from mink_tokenizer.training import train_byte_bpe, TrainingConfig, SequenceCorpus, save_training_artifact, load_training_artifact
    with tempfile.TemporaryDirectory() as td:
        corpus = SequenceCorpus([b"hello " * 20], corpus_id="t")
        run = train_byte_bpe(corpus, TrainingConfig(vocab_size=265, implementation="compact"))
        p = Path(td) / "a.json"
        save_training_artifact(run, p, overwrite=True)
        loaded = load_training_artifact(p)
        assert loaded.tokenizer.tokenizer_hash() == run.tokenizer_hash
        # retrain identical
        run2 = train_byte_bpe(SequenceCorpus([b"hello " * 20], corpus_id="t"), TrainingConfig(vocab_size=265, implementation="compact"))
        assert run2.tokenizer_hash == run.tokenizer_hash


def test_training_config_invalid():
    try:
        TrainingConfig(vocab_size=100)
    except Exception:
        return
    raise AssertionError("expected error")


def test_directory_corpus_chunk_boundary_changes_result():
    # chunking changes objective: document as a single doc vs split
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "f.txt").write_bytes(b"abc" * 100)
        from mink_tokenizer.training import DirectoryCorpus
        c1 = DirectoryCorpus(root, chunk_bytes=None)
        c2 = DirectoryCorpus(root, chunk_bytes=10)
        f1, n1, b1 = __import__("mink_tokenizer.training", fromlist=["fingerprint_corpus"]).fingerprint_corpus(c1)
        f2, n2, b2 = __import__("mink_tokenizer.training", fromlist=["fingerprint_corpus"]).fingerprint_corpus(c2)
        assert f1 != f2  # different boundaries -> different fingerprint
        assert n1 != n2


# deterministic tie-break: min over counts
def test_tie_break_deterministic():
    docs = [b"ab cd ef " * 50]
    r1 = ByteBPETokenizer.train(iter(docs), 262).merges
    r2 = ByteBPETokenizer.train(iter(docs), 262).merges
    assert r1 == r2
