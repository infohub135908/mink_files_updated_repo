"""Native, deterministic byte-BPE training over a narrow corpus interface.

Mission B prototype scope:

* corpora are ordered, re-iterable streams of byte documents; no random access,
  token IDs, or pre-tokenised input is required;
* training is the existing reference-compatible incremental BPE trainer;
* every run records a boundary-sensitive corpus fingerprint, its configuration,
  and the tokenizer hash;
* artifacts are canonical JSON with an embedded manifest digest and an atomic
  write, so truncation or mutation is detectable.

The prototype still keeps the training corpus and occurrence indexes in memory.
That is a documented limitation, not a production streaming trainer claim.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator, Protocol, runtime_checkable

from .bpe import BYTE_OFFSET, ByteBPETokenizer
from .bpe_train_fast import IncrementalBPETrainer
from .storage import atomic_write_bytes, canonical_json_bytes, sha256_bytes

ARTIFACT_FORMAT = "mink_bpe_training_artifact"
ARTIFACT_VERSION = 1
CORPUS_FINGERPRINT_DOMAIN = b"MINK_BPE_CORPUS_V1"
_INITIAL_CORPUS_HASH = hashlib.sha256(CORPUS_FINGERPRINT_DOMAIN).hexdigest()


class TrainingError(ValueError):
    """Base class for invalid training inputs or artifacts."""


class TrainingArtifactError(TrainingError):
    """Raised when a saved training artifact is invalid or corrupt."""


@runtime_checkable
class TrainingCorpus(Protocol):
    """Ordered, re-iterable source of byte documents.

    ``iter(corpus)`` may be called more than once and must produce the same
    documents in the same order for a deterministic run.  Implementations must
    not depend on tokenizer random access or pre-tokenised shards.
    """

    @property
    def corpus_id(self) -> str: ...

    def __iter__(self) -> Iterator[bytes]: ...


def _validate_corpus_id(corpus_id: str) -> str:
    if not isinstance(corpus_id, str) or not corpus_id or "\x00" in corpus_id or len(corpus_id) > 512:
        raise TrainingError("corpus ID must be a nonempty NUL-free string of at most 512 characters")
    return corpus_id


def _corpus_step(previous: str, data: bytes) -> str:
    digest = hashlib.sha256()
    digest.update(bytes.fromhex(previous))
    digest.update(len(data).to_bytes(8, "little"))
    digest.update(hashlib.sha256(data).digest())
    return digest.hexdigest()


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for one deterministic byte-BPE training run."""

    vocab_size: int
    implementation: str = "incremental"

    def __post_init__(self) -> None:
        if isinstance(self.vocab_size, bool) or not isinstance(self.vocab_size, int):
            raise TrainingError("vocabulary size must be an integer")
        if self.vocab_size < BYTE_OFFSET + 256:
            raise TrainingError(f"vocabulary size must be at least {BYTE_OFFSET + 256}")
        if self.implementation not in ("incremental", "reference", "compact", "weighted", "packed"):
            raise TrainingError("implementation must be 'incremental', 'reference', 'compact', 'weighted', or 'packed'")

    def to_dict(self) -> dict:
        return {"vocab_size": self.vocab_size, "implementation": self.implementation}


@dataclass
class TrainingRun:
    """Result and provenance for one completed training run."""

    tokenizer: ByteBPETokenizer
    corpus_id: str
    corpus_fingerprint: str
    config: TrainingConfig
    documents: int
    source_bytes: int
    seconds: float

    @property
    def tokenizer_hash(self) -> str:
        return self.tokenizer.tokenizer_hash()

    def summary(self) -> dict:
        return {"corpus_id": self.corpus_id, "corpus_fingerprint": self.corpus_fingerprint,
                "documents": self.documents, "source_bytes": self.source_bytes,
                "seconds": self.seconds, "tokenizer_hash": self.tokenizer_hash,
                "vocab_size": self.tokenizer.vocab_size, "merges": len(self.tokenizer.merges),
                "config": self.config.to_dict()}


class SequenceCorpus:
    """Re-iterable corpus over an in-memory sequence of byte documents."""

    def __init__(self, documents: Iterable[bytes], corpus_id: str = "sequence"):
        values = []
        for document in documents:
            if not isinstance(document, (bytes, bytearray, memoryview)):
                raise TrainingError("corpus documents must be bytes-like")
            values.append(bytes(document))
        self._documents = values
        self._corpus_id = _validate_corpus_id(corpus_id)

    @property
    def corpus_id(self) -> str: return self._corpus_id

    def __iter__(self) -> Iterator[bytes]: return iter(self._documents)

    def __len__(self) -> int: return len(self._documents)


class SyntheticCorpus:
    """Deterministic, generated corpus with repeated text-like structure.

    The generator is intentionally simple and dependency-free.  It produces
    repeated word and punctuation patterns so BPE merges are exercised, while a
    per-document RNG keeps document boundaries and content reproducible.
    """

    WORDS = (
        b"alpha", b"beta", b"gamma", b"delta", b"system", b"memory", b"process",
        b"token", b"model", b"network", b"buffer", b"kernel", b"thread", b"packet",
        b"security", b"protocol", b"function", b"register", b"compile", b"debug",
        b"assert", b"return", b"struct", b"pointer", b"alloc", b"free", b"stack",
        b"heap", b"cache", b"vector", b"matrix", b"gradient", b"tensor", b"layer",
    )
    PUNCTUATION = (b".", b",", b":", b";", b"\n", b" - ", b" (", b") ")

    def __init__(self, document_count: int = 64, document_bytes: int = 4096,
                 seed: int = 20261201, corpus_id: str = "synthetic"):
        if isinstance(document_count, bool) or not isinstance(document_count, int) or document_count < 0:
            raise TrainingError("document count must be a nonnegative integer")
        if isinstance(document_bytes, bool) or not isinstance(document_bytes, int) or document_bytes < 1:
            raise TrainingError("document size must be a positive integer")
        self.document_count = document_count
        self.document_bytes = document_bytes
        self.seed = int(seed)
        self._corpus_id = _validate_corpus_id(corpus_id)

    @property
    def corpus_id(self) -> str: return self._corpus_id

    def _document(self, index: int) -> bytes:
        rng = random.Random((self.seed << 32) ^ index)
        chunks: list[bytes] = []
        size = 0
        while size < self.document_bytes:
            word = self.WORDS[rng.randrange(len(self.WORDS))]
            punctuation = self.PUNCTUATION[rng.randrange(len(self.PUNCTUATION))]
            piece = word + punctuation
            chunks.append(piece); size += len(piece)
        return b"".join(chunks)[:self.document_bytes]

    def __iter__(self) -> Iterator[bytes]:
        for index in range(self.document_count):
            yield self._document(index)


class DirectoryCorpus:
    """Corpus over files in a directory, in stable relative-path order.

    ``chunk_bytes`` splits each file into deterministic fixed-size documents so
    a directory of large files can still be consumed as a document stream.
    """

    def __init__(self, root: str | Path, *, suffixes: Iterable[str] | None = None,
                 chunk_bytes: int | None = None, corpus_id: str | None = None):
        self.root = Path(root)
        if not self.root.is_dir(): raise TrainingError(f"corpus directory does not exist: {self.root}")
        self.suffixes = tuple(suffixes) if suffixes is not None else None
        if chunk_bytes is not None and (isinstance(chunk_bytes, bool) or not isinstance(chunk_bytes, int) or chunk_bytes < 1):
            raise TrainingError("chunk size must be a positive integer")
        self.chunk_bytes = chunk_bytes
        self._corpus_id = _validate_corpus_id(corpus_id or f"directory:{self.root.name}")

    @property
    def corpus_id(self) -> str: return self._corpus_id

    def _files(self) -> list[Path]:
        files = [path for path in self.root.rglob("*") if path.is_file()]
        if self.suffixes is not None: files = [path for path in files if path.suffix in self.suffixes]
        return sorted(files, key=lambda path: path.relative_to(self.root).as_posix())

    def __iter__(self) -> Iterator[bytes]:
        for path in self._files():
            data = path.read_bytes()
            if self.chunk_bytes is None:
                yield data
            else:
                for start in range(0, len(data), self.chunk_bytes):
                    yield data[start:start + self.chunk_bytes]


def fingerprint_corpus(corpus: TrainingCorpus) -> tuple[str, int, int]:
    """Return ``(fingerprint, documents, bytes)`` for a corpus.

    The fingerprint covers document boundaries as well as content: moving a
    byte across a document boundary changes it.  This makes corpus provenance
    explicit instead of pretending that a concatenated byte count is enough.
    """
    if not isinstance(corpus, TrainingCorpus) and not (hasattr(corpus, "corpus_id") and hasattr(corpus, "__iter__")):
        raise TrainingError("corpus must provide corpus_id and __iter__")
    _validate_corpus_id(getattr(corpus, "corpus_id", None))
    fingerprint = _INITIAL_CORPUS_HASH
    documents = source_bytes = 0
    for document in corpus:
        if not isinstance(document, (bytes, bytearray, memoryview)):
            raise TrainingError("corpus documents must be bytes-like")
        data = bytes(document)
        fingerprint = _corpus_step(fingerprint, data)
        documents += 1; source_bytes += len(data)
    return fingerprint, documents, source_bytes


def _hashed_documents(corpus: TrainingCorpus, state: dict) -> Iterator[bytes]:
    fingerprint = _INITIAL_CORPUS_HASH
    documents = source_bytes = 0
    for document in corpus:
        if not isinstance(document, (bytes, bytearray, memoryview)):
            raise TrainingError("corpus documents must be bytes-like")
        data = bytes(document)
        fingerprint = _corpus_step(fingerprint, data)
        documents += 1; source_bytes += len(data)
        yield data
    state["fingerprint"] = fingerprint
    state["documents"] = documents
    state["source_bytes"] = source_bytes


def train_byte_bpe(corpus: TrainingCorpus, config: TrainingConfig | int, *,
                   clock: Callable[[], float] = time.perf_counter,
                    merge_prefix: list | None = None) -> TrainingRun:
    """Train a native byte-BPE tokenizer deterministically from ``corpus``.

    ``config`` may be a :class:`TrainingConfig` or a vocabulary size for the
    default incremental implementation.  The corpus is iterated exactly once;
    its fingerprint is computed while documents stream into the trainer.
    """
    if isinstance(config, int) and not isinstance(config, bool):
        config = TrainingConfig(vocab_size=config)
    if not isinstance(config, TrainingConfig):
        raise TrainingError("config must be a TrainingConfig or vocabulary size")
    corpus_id = _validate_corpus_id(getattr(corpus, "corpus_id", None))
    state: dict = {}
    documents = _hashed_documents(corpus, state)
    started = clock()
    prefix = merge_prefix
    if config.implementation == "incremental":
        tokenizer = IncrementalBPETrainer(ByteBPETokenizer, documents, None).train(config.vocab_size, merge_prefix=prefix) if False else IncrementalBPETrainer(ByteBPETokenizer, documents, None).train(config.vocab_size)
    elif config.implementation == "compact":
        from .bpe_train_compact import CompactIncrementalBPETrainer
        tokenizer = CompactIncrementalBPETrainer(ByteBPETokenizer, documents, None).train(config.vocab_size)
    elif config.implementation == "weighted":
        from .bpe_train_compact import WeightedUnitBPETrainer
        tokenizer = WeightedUnitBPETrainer(ByteBPETokenizer, documents, None).train(config.vocab_size)
    elif config.implementation == "packed":
        from .bpe_train_packed import PackedBPETrainer
        tokenizer = PackedBPETrainer(ByteBPETokenizer, documents, None).train(config.vocab_size, merge_prefix=prefix)
    else:
        tokenizer = ByteBPETokenizer.train(documents, config.vocab_size)
    seconds = clock() - started
    if "fingerprint" not in state:
        raise TrainingError("corpus was not fully consumed during training")
    if tokenizer.vocab_size != config.vocab_size:
        raise TrainingError(f"trainer produced vocabulary size {tokenizer.vocab_size}, expected {config.vocab_size}")
    return TrainingRun(tokenizer=tokenizer, corpus_id=corpus_id, corpus_fingerprint=state["fingerprint"],
                       config=config, documents=state["documents"], source_bytes=state["source_bytes"],
                       seconds=seconds)


def artifact_payload(run: TrainingRun) -> dict:
    """Build the canonical, self-describing artifact payload for a run."""
    tokenizer = run.tokenizer.to_dict()
    training = {"corpus_id": run.corpus_id, "corpus_fingerprint": run.corpus_fingerprint,
                "documents": run.documents, "source_bytes": run.source_bytes,
                "seconds": run.seconds, "tokenizer_sha256": run.tokenizer_hash,
                "vocab_size": run.tokenizer.vocab_size, "merges": len(run.tokenizer.merges),
                "config": run.config.to_dict()}
    body = {"format": ARTIFACT_FORMAT, "version": ARTIFACT_VERSION,
            "tokenizer": tokenizer, "training": training}
    # The manifest digest covers semantic identity only. Wall-clock training
    # time (training.seconds) is operational metadata and is excluded so that
    # two identical training runs produce the same manifest digest.
    digest_body = {"format": body["format"], "version": body["version"],
                   "tokenizer": body["tokenizer"],
                   "training": {k: v for k, v in training.items() if k != "seconds"}}
    body["manifest_sha256"] = sha256_bytes(canonical_json_bytes(digest_body))
    return body


def save_training_artifact(run: TrainingRun, path: str | Path, *, overwrite: bool = False) -> Path:
    """Atomically write a verifiable training artifact."""
    target = Path(path)
    payload = artifact_payload(run)
    atomic_write_bytes(target, canonical_json_bytes(payload) + b"\n", overwrite=overwrite)
    return target


@dataclass(frozen=True)
class LoadedArtifact:
    tokenizer: ByteBPETokenizer
    training: dict
    path: Path

    @property
    def corpus_fingerprint(self) -> str: return self.training["corpus_fingerprint"]


def load_training_artifact(path: str | Path, *, expected_corpus_fingerprint: str | None = None) -> LoadedArtifact:
    """Load and verify a training artifact; never trusts embedded counts alone."""
    target = Path(path)
    try:
        raw = target.read_bytes()
    except OSError as exc:
        raise TrainingArtifactError(f"cannot read artifact: {target}") from exc
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TrainingArtifactError("artifact is not valid UTF-8 JSON") from exc
    if not isinstance(payload, dict) or payload.get("format") != ARTIFACT_FORMAT:
        raise TrainingArtifactError("unsupported training artifact format")
    if payload.get("version") != ARTIFACT_VERSION:
        raise TrainingArtifactError("unsupported training artifact version")
    supplied = payload.pop("manifest_sha256", None)
    digest_payload = {"format": payload.get("format"), "version": payload.get("version"),
                      "tokenizer": payload.get("tokenizer"),
                      "training": {k: v for k, v in (payload.get("training") or {}).items() if k != "seconds"}}
    if not isinstance(supplied, str) or not hmac.compare_digest(supplied, sha256_bytes(canonical_json_bytes(digest_payload))):
        raise TrainingArtifactError("artifact manifest digest mismatch")
    tokenizer_payload = payload.get("tokenizer"); training = payload.get("training")
    if not isinstance(tokenizer_payload, dict) or not isinstance(training, dict):
        raise TrainingArtifactError("artifact is missing tokenizer or training metadata")
    try:
        tokenizer = ByteBPETokenizer.from_dict(tokenizer_payload)
    except (KeyError, TypeError, ValueError) as exc:
        raise TrainingArtifactError("artifact tokenizer is invalid") from exc
    if not hmac.compare_digest(tokenizer.tokenizer_hash(), str(training.get("tokenizer_sha256", ""))):
        raise TrainingArtifactError("artifact tokenizer hash mismatch")
    if training.get("vocab_size") != tokenizer.vocab_size or training.get("merges") != len(tokenizer.merges):
        raise TrainingArtifactError("artifact training metadata disagrees with tokenizer")
    config = training.get("config")
    if not isinstance(config, dict) or config.get("vocab_size") != tokenizer.vocab_size or config.get("implementation") not in ("incremental", "reference", "compact", "weighted", "packed"):
        raise TrainingArtifactError("artifact training configuration is invalid")
    if not isinstance(training.get("corpus_id"), str) or not training["corpus_id"]:
        raise TrainingArtifactError("artifact corpus ID is invalid")
    if not isinstance(training.get("documents"), int) or training["documents"] < 0 or not isinstance(training.get("source_bytes"), int) or training["source_bytes"] < 0:
        raise TrainingArtifactError("artifact document counts are invalid")
    fingerprint = training.get("corpus_fingerprint")
    if not isinstance(fingerprint, str) or len(fingerprint) != 64 or any(character not in "0123456789abcdef" for character in fingerprint):
        raise TrainingArtifactError("artifact corpus fingerprint is invalid")
    if expected_corpus_fingerprint is not None and not hmac.compare_digest(fingerprint, expected_corpus_fingerprint):
        raise TrainingArtifactError("artifact was trained from a different corpus")
    return LoadedArtifact(tokenizer=tokenizer, training=training, path=target)


CHECKPOINT_FORMAT = "mink_bpe_checkpoint"
CHECKPOINT_VERSION = 1


def save_checkpoint(path, checkpoint: dict) -> None:
    target = Path(path)
    data = {"format": CHECKPOINT_FORMAT, "version": CHECKPOINT_VERSION, **checkpoint}
    # ensure merges serializable
    data["merges"] = [list(m) for m in checkpoint.get("merges", [])]
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_bytes(canonical_json_bytes(data) + b"\n")
    os.replace(tmp, target)


def load_checkpoint(path) -> dict:
    target = Path(path)
    try:
        raw = target.read_bytes()
    except OSError as exc:
        raise TrainingError(f"cannot read checkpoint: {target}") from exc
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TrainingError("checkpoint is not valid UTF-8 JSON") from exc
    if not isinstance(data, dict) or data.get("format") != CHECKPOINT_FORMAT:
        raise TrainingError("unsupported checkpoint format")
    if data.get("version") != CHECKPOINT_VERSION:
        raise TrainingError("unsupported checkpoint version")
    if not isinstance(data.get("corpus_fingerprint"), str):
        raise TrainingError("checkpoint missing corpus fingerprint")
    if not isinstance(data.get("merges"), list):
        raise TrainingError("checkpoint missing merges")
    data["merges"] = [tuple(m) for m in data["merges"]]
    return data
