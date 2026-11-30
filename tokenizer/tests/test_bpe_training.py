"""Mission B: deterministic native byte-BPE training, corpus, and artifacts."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from support import ROOT, SRC  # noqa: F401  (ensures src is on sys.path)
from mink_tokenizer.bpe import BYTE_OFFSET, SPECIAL_TOKENS
from mink_tokenizer.storage import ExistingShardError, canonical_json_bytes, sha256_bytes
from mink_tokenizer.streaming import SourceDocument, TokenShardReader, TokenShardWriter, encode_documents
from mink_tokenizer.training import (ARTIFACT_FORMAT, ARTIFACT_VERSION, DirectoryCorpus,
                                     SequenceCorpus, SyntheticCorpus, TrainingArtifactError,
                                     TrainingConfig, TrainingError,
                                     fingerprint_corpus, load_training_artifact,
                                     save_training_artifact, train_byte_bpe)

ALL_BYTES = bytes(range(256))


def _synthetic(documents: int = 32, size: int = 1024, seed: int = 7) -> SyntheticCorpus:
    return SyntheticCorpus(document_count=documents, document_bytes=size, seed=seed)


def test_deterministic_and_configurable() -> None:
    for vocab_size in (259, 300, 340):
        first = train_byte_bpe(_synthetic(), TrainingConfig(vocab_size=vocab_size))
        second = train_byte_bpe(_synthetic(), TrainingConfig(vocab_size=vocab_size))
        assert first.tokenizer_hash == second.tokenizer_hash
        assert first.corpus_fingerprint == second.corpus_fingerprint
        assert first.tokenizer.vocab_size == vocab_size
        assert len(first.tokenizer.merges) == vocab_size - BYTE_OFFSET - 256
        assert first.tokenizer.special_tokens == SPECIAL_TOKENS
        for value in range(256):
            assert first.tokenizer.encode_bytes(bytes([value])).ids == [BYTE_OFFSET + value]
        assert first.tokenizer.encode_bytes(b"").ids == []
        encoded = first.tokenizer.encode_bytes(ALL_BYTES)
        assert first.tokenizer.decode_bytes(encoded.ids) == ALL_BYTES
        text = b"system memory process token network " * 20
        assert first.tokenizer.decode_bytes(first.tokenizer.encode_bytes(text).ids) == text


def test_incremental_matches_reference() -> None:
    documents = [document for document in _synthetic(24, 768, seed=11)]
    documents += [bytes((index * 37 + offset) % 256 for offset in range(256)) for index in range(4)]
    corpus = SequenceCorpus(documents, corpus_id="differential")
    incremental = train_byte_bpe(corpus, TrainingConfig(vocab_size=320, implementation="incremental"))
    reference = train_byte_bpe(corpus, TrainingConfig(vocab_size=320, implementation="reference"))
    assert incremental.tokenizer_hash == reference.tokenizer_hash
    assert incremental.tokenizer.to_dict() == reference.tokenizer.to_dict()
    assert incremental.corpus_fingerprint == reference.corpus_fingerprint


def test_corpus_fingerprint_is_boundary_sensitive() -> None:
    documents = [b"alpha beta", b"gamma delta", b"epsilon"]
    base, count, size = fingerprint_corpus(SequenceCorpus(documents))
    assert (count, size) == (3, 28)
    assert fingerprint_corpus(SequenceCorpus(documents))[0] == base
    changed = [b"alpha beta", b"gamma delta", b"epsilon!"]
    assert fingerprint_corpus(SequenceCorpus(changed))[0] != base
    reordered = [documents[1], documents[0], documents[2]]
    assert fingerprint_corpus(SequenceCorpus(reordered))[0] != base
    joined = [b"alpha beta" + b"gamma delta", b"epsilon"]
    assert fingerprint_corpus(SequenceCorpus(joined))[0] != base
    assert fingerprint_corpus(SequenceCorpus([]))[0] == fingerprint_corpus(SequenceCorpus([]))[0]


def test_one_shot_corpus_is_fingerprinted_during_training() -> None:
    documents = [b"one two three", b"three two one", b"one one two"]

    class OneShot:
        corpus_id = "one-shot"
        def __init__(self): self.consumed = False
        def __iter__(self):
            assert not self.consumed, "corpus iterated twice"
            self.consumed = True
            return iter(documents)

    corpus = OneShot()
    run = train_byte_bpe(corpus, TrainingConfig(vocab_size=259))
    assert corpus.consumed and run.documents == 3 and run.source_bytes == len(b"".join(documents))
    assert run.corpus_fingerprint == fingerprint_corpus(SequenceCorpus(documents))[0]


def test_artifact_round_trip_and_overwrite_protection() -> None:
    run = train_byte_bpe(_synthetic(16, 512, seed=13), TrainingConfig(vocab_size=300))
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "artifact.json"
        save_training_artifact(run, path)
        loaded = load_training_artifact(path, expected_corpus_fingerprint=run.corpus_fingerprint)
        assert loaded.tokenizer.tokenizer_hash() == run.tokenizer_hash
        assert loaded.training["documents"] == run.documents
        assert loaded.training["source_bytes"] == run.source_bytes
        sample = b"system memory process"
        assert loaded.tokenizer.encode_bytes(sample).ids == run.tokenizer.encode_bytes(sample).ids
        try: save_training_artifact(run, path)
        except ExistingShardError: pass
        else: raise AssertionError("artifact overwrite was not refused")
        save_training_artifact(run, path, overwrite=True)
        assert json.loads(path.read_text(encoding="utf-8"))["format"] == ARTIFACT_FORMAT


def _rewrite_manifest(payload: dict) -> bytes:
    payload.pop("manifest_sha256", None)
    payload["manifest_sha256"] = sha256_bytes(canonical_json_bytes(payload))
    return canonical_json_bytes(payload) + b"\n"


def test_artifact_corruption_is_detected() -> None:
    run = train_byte_bpe(_synthetic(12, 384, seed=17), TrainingConfig(vocab_size=280))
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "artifact.json"
        save_training_artifact(run, path)
        original = json.loads(path.read_text(encoding="utf-8"))

        mutated = json.loads(json.dumps(original))
        mutated["tokenizer"]["pieces_base64"][-1] = "AAAA"
        path.write_bytes(canonical_json_bytes(mutated) + b"\n")
        try: load_training_artifact(path)
        except TrainingArtifactError: pass
        else: raise AssertionError("manifest digest mutation was accepted")

        mutated = json.loads(json.dumps(original))
        mutated["training"]["vocab_size"] += 1
        path.write_bytes(_rewrite_manifest(mutated))
        try: load_training_artifact(path)
        except TrainingArtifactError: pass
        else: raise AssertionError("metadata/tokenizer disagreement was accepted")

        mutated = json.loads(json.dumps(original))
        mutated["tokenizer"]["merges"][-1][2] += 1
        path.write_bytes(_rewrite_manifest(mutated))
        try: load_training_artifact(path)
        except TrainingArtifactError: pass
        else: raise AssertionError("structurally invalid tokenizer was accepted")

        mutated = json.loads(json.dumps(original))
        mutated["format"] = "other"
        path.write_bytes(_rewrite_manifest(mutated))
        try: load_training_artifact(path)
        except TrainingArtifactError: pass
        else: raise AssertionError("unsupported artifact format was accepted")

        mutated = json.loads(json.dumps(original))
        mutated["version"] = ARTIFACT_VERSION + 1
        path.write_bytes(_rewrite_manifest(mutated))
        try: load_training_artifact(path)
        except TrainingArtifactError: pass
        else: raise AssertionError("unsupported artifact version was accepted")

        path.write_bytes(b"{\"format\": ")
        try: load_training_artifact(path)
        except TrainingArtifactError: pass
        else: raise AssertionError("truncated artifact was accepted")

        save_training_artifact(run, path, overwrite=True)
        try: load_training_artifact(path, expected_corpus_fingerprint="0" * 64)
        except TrainingArtifactError: pass
        else: raise AssertionError("wrong expected corpus fingerprint was accepted")


def test_directory_corpus_order_chunking_and_suffixes() -> None:
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp); (root / "sub").mkdir()
        (root / "b.bin").write_bytes(b"beta gamma")
        (root / "a.bin").write_bytes(b"alpha beta")
        (root / "sub" / "c.txt").write_bytes(b"gamma delta epsilon")
        (root / "ignored.md").write_bytes(b"ignore me")
        corpus = DirectoryCorpus(root, suffixes=(".bin", ".txt"))
        documents = list(corpus)
        assert documents == [b"alpha beta", b"beta gamma", b"gamma delta epsilon"]
        assert fingerprint_corpus(corpus)[0] == fingerprint_corpus(SequenceCorpus(documents))[0]
        chunked = DirectoryCorpus(root, suffixes=(".bin", ".txt"), chunk_bytes=4)
        chunks = list(chunked)
        assert chunks[:3] == [b"alph", b"a be", b"ta"]
        assert fingerprint_corpus(chunked)[0] != fingerprint_corpus(corpus)[0]
        only_bin = DirectoryCorpus(root, suffixes=(".bin",))
        assert list(only_bin) == [b"alpha beta", b"beta gamma"]
        empty = DirectoryCorpus(root, suffixes=(".none",))
        assert list(empty) == []
        assert train_byte_bpe(empty, TrainingConfig(vocab_size=259)).tokenizer.vocab_size == 259
        try: train_byte_bpe(empty, TrainingConfig(vocab_size=300))
        except TrainingError: pass
        else: raise AssertionError("empty corpus silently produced a smaller vocabulary")


def test_invalid_configuration_and_documents() -> None:
    for vocab_size in (258, 0, -1, True):
        try: TrainingConfig(vocab_size=vocab_size)
        except TrainingError: pass
        else: raise AssertionError(f"invalid vocabulary size accepted: {vocab_size!r}")
    for implementation in ("fast", "", None):
        try: TrainingConfig(vocab_size=300, implementation=implementation)
        except TrainingError: pass
        else: raise AssertionError(f"invalid implementation accepted: {implementation!r}")
    try: train_byte_bpe(SequenceCorpus([b"ok", "not bytes"]), 259)
    except TrainingError: pass
    else: raise AssertionError("non-bytes document was accepted")
    try: SequenceCorpus([], corpus_id="")
    except TrainingError: pass
    else: raise AssertionError("empty corpus ID was accepted")


def test_trained_artifact_integrates_with_storage() -> None:
    run = train_byte_bpe(_synthetic(16, 512, seed=23), TrainingConfig(vocab_size=300))
    documents = [SourceDocument(f"doc-{index}", bytes((index * 41 + offset) % 256 for offset in range(96)),
                                "integration") for index in range(6)]
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp); artifact_path = root / "artifact.json"
        save_training_artifact(run, artifact_path)
        loaded = load_training_artifact(artifact_path)
        shard_root = root / "shards"; shard_root.mkdir()
        writer = TokenShardWriter(shard_root, "integration", loaded.tokenizer)
        result = encode_documents(documents, loaded.tokenizer, writer)
        assert result["sink"]["documents"] == len(documents)
        reader = TokenShardReader(shard_root, "integration", loaded.tokenizer)
        reader.verify()
        assert reader.manifest["tokenizer_hash"] == loaded.tokenizer.tokenizer_hash()
        for ordinal, document in enumerate(documents):
            row, ids, offsets = reader.get_document(ordinal)
            assert row["document_id"] == document.document_id
            assert loaded.tokenizer.decode_bytes(ids) == document.data
        reader.close()


def test_training_cli_round_trip() -> None:
    with tempfile.TemporaryDirectory() as temp:
        output = Path(temp) / "artifact.json"
        command = [sys.executable, str(ROOT / "tools" / "train_bpe_corpus.py"),
                   "--documents", "8", "--doc-bytes", "256", "--vocab-size", "280",
                   "--output", str(output)]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=120)
        assert completed.returncode == 0, completed.stderr[-2000:]
        summary = json.loads(completed.stdout)
        assert output.exists() and summary["vocab_size"] == 280
        verify = subprocess.run([sys.executable, str(ROOT / "tools" / "train_bpe_corpus.py"),
                                 "--verify-only", "--output", str(output)],
                                capture_output=True, text=True, timeout=120)
        assert verify.returncode == 0, verify.stderr[-2000:]
        assert json.loads(verify.stdout)["verified"] is True


def main() -> None:
    tests = [test_deterministic_and_configurable, test_incremental_matches_reference,
             test_corpus_fingerprint_is_boundary_sensitive, test_one_shot_corpus_is_fingerprinted_during_training,
             test_artifact_round_trip_and_overwrite_protection, test_artifact_corruption_is_detected,
             test_directory_corpus_order_chunking_and_suffixes, test_invalid_configuration_and_documents,
             test_trained_artifact_integrates_with_storage, test_training_cli_round_trip]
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
