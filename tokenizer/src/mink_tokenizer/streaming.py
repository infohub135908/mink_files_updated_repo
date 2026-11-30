"""Recoverable, bounded-memory document token shards (format v3).

Format v3 adds a fixed-width ``index.off`` random-access index and uses a
disk-backed uniqueness catalog while writing.  The JSONL index remains the
authoritative document metadata; every derived structure can be rebuilt from
it.  Format v1 sibling files and format v2 directories remain readable.
"""
from __future__ import annotations

import array
import hashlib
import json
import os
import shutil
import sqlite3
import struct
import tempfile
import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator, Protocol

from .bpe import BYTE_OFFSET
from .storage import (CorruptShardError, ExistingShardError, IncompleteShardError,
                      InvalidShardConfiguration, RecoveryError, ShardLock,
                      SourceMismatchError, UnsupportedFormatError, atomic_write_bytes,
                      canonical_json_bytes, fsync_handle, hash_file_streaming,
                      sha256_bytes, validate_shard_id)

FORMAT_VERSION = 3
SUPPORTED_READ_VERSIONS = (2, 3)
_INITIAL_SOURCE_HASH = hashlib.sha256(b"MINK_SOURCE_PREFIX_V1").hexdigest()
_INITIAL_COMMIT_HASH = "0" * 64
_FILES_V2 = ("ids.bin", "index.jsonl", "commits.jsonl")
_FILES_V3 = ("ids.bin", "index.jsonl", "index.off", "commits.jsonl")
_OFFSET_RECORD = struct.Struct("<QQQII")  # index_offset, ids_byte_start, token_start, token_count, source_bytes
OFFSET_RECORD_SIZE = _OFFSET_RECORD.size


@dataclass(frozen=True)
class SourceDocument:
    document_id: str
    data: bytes
    source_id: str = "synthetic"


class TokenSink(Protocol):
    def write(self, document: SourceDocument, ids: list[int], offsets: list[tuple[int, int]]) -> None: ...
    def close(self) -> dict: ...


def token_dtype(max_token_id: int) -> tuple[str, int]:
    if max_token_id < 0: raise ValueError("maximum token ID cannot be negative")
    if max_token_id <= 0xFFFF: return "uint16_le", 2
    if max_token_id <= 0xFFFFFFFF: return "uint32_le", 4
    raise ValueError("tokenizer IDs exceed uint32; no safe shard dtype is available")


def _pack_ids(ids: list[int], width: int) -> bytes:
    limit = 0xFFFF if width == 2 else 0xFFFFFFFF
    if any(not 0 <= token_id <= limit for token_id in ids): raise OverflowError("token ID does not fit declared shard dtype")
    values = array.array("H" if width == 2 else "I", ids)
    if values.itemsize != width: raise RuntimeError("unexpected native integer width")
    if os.sys.byteorder != "little": values.byteswap()
    return values.tobytes()


def _small_json(path: Path) -> dict:
    try:
        with path.open("rb") as handle: return json.loads(handle.read().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CorruptShardError(f"invalid metadata file: {path}") from exc


def _source_record(document: SourceDocument, ordinal: int) -> dict:
    if not isinstance(document.document_id, str) or not document.document_id or "\x00" in document.document_id or len(document.document_id) > 1024:
        raise InvalidShardConfiguration("document ID must be a nonempty NUL-free string of at most 1024 characters")
    if not isinstance(document.source_id, str) or "\x00" in document.source_id or len(document.source_id) > 1024:
        raise InvalidShardConfiguration("source ID must be a NUL-free string of at most 1024 characters")
    return {"ordinal": ordinal, "document_id": document.document_id, "source_id": document.source_id,
            "source_bytes": len(document.data), "source_sha256": hashlib.sha256(document.data).hexdigest()}


def _source_step(previous: str, record: dict) -> str:
    digest = hashlib.sha256(); digest.update(bytes.fromhex(previous)); digest.update(canonical_json_bytes(record)); return digest.hexdigest()


def _line_bytes(value: dict) -> bytes: return canonical_json_bytes(value) + b"\n"


UINT64_MAX = (1 << 64) - 1


def _offset_bytes(offsets: list[tuple[int, int]]) -> bytes:
    return b"".join(struct.pack("<QQ",
        UINT64_MAX if start == -1 else start,
        UINT64_MAX if end == -1 else end) for start, end in offsets)


def _unpack_offsets(data: bytes, count: int) -> list[tuple[int, int]]:
    offsets = []
    for index in range(count):
        start, end = struct.unpack_from("<QQ", data, index * 16)
        offsets.append((
            -1 if start == UINT64_MAX else start,
            -1 if end == UINT64_MAX else end
        ))
    return offsets


def _row_from_line(line: bytes, path: Path) -> dict:
    try: return json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc: raise CorruptShardError(f"invalid index record in {path}") from exc


def _offset_record(row: dict, index_offset: int) -> bytes:
    return _OFFSET_RECORD.pack(index_offset, row["ids_byte_start"], row["token_start"],
                               row["token_count"], row["source_bytes"])


@contextmanager
def _catalog_connection(path: Path):
    """Open a bounded-cache, disk-backed uniqueness/ordinal catalog."""
    connection = sqlite3.connect(str(path), timeout=30)
    try:
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("PRAGMA temp_store=FILE")
        connection.execute("PRAGMA cache_size=-8192")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS documents("
            "document_id TEXT PRIMARY KEY, ordinal INTEGER NOT NULL, index_offset INTEGER NOT NULL)")
        yield connection
    finally:
        connection.close()


def _validate_index(stage: Path, state: dict, width: int, offset_mode: str, *,
                    version: int = FORMAT_VERSION, uniqueness_db: Path | None = None,
                    stats: dict | None = None) -> None:
    """Single-pass index validation with disk-backed duplicate detection.

    The uniqueness catalog is never authoritative.  It is a derived SQLite
    table with a bounded page cache; every row is rebuilt from the JSONL index.

    When ``stats`` is supplied (the reader uses this), the number of index and
    offset records read during validation is accumulated so callers can see
    that verification is a full-shard scan, not an O(1) lookup.
    """
    path = stage / "index.jsonl"
    expected = {"documents": 0, "tokens": 0, "source_bytes": 0, "ids_bytes": 0,
                "offsets_bytes": 0, "index_off_bytes": 0}
    chain = _INITIAL_SOURCE_HASH
    consumed = 0
    temporary: tempfile.TemporaryDirectory | None = None
    catalog_path = uniqueness_db
    if catalog_path is None:
        temporary = tempfile.TemporaryDirectory(prefix="mink-unique-")
        catalog_path = Path(temporary.name) / "catalog.sqlite"
    try:
        with _catalog_connection(catalog_path) as catalog:
            catalog.execute("DELETE FROM documents")
            try:
                off_handle = (stage / "index.off").open("rb") if version >= 3 else None
            except OSError as exc:
                raise CorruptShardError("fixed-width offset index is missing") from exc
            pending: list[tuple[str, int, int]] = []
            try:
                try:
                    handle = path.open("rb")
                except OSError as exc:
                    raise CorruptShardError("document index is missing") from exc
                with handle:
                    while consumed < state["index_bytes"]:
                        before = consumed
                        line = handle.readline()
                        if not line or not line.endswith(b"\n"):
                            raise CorruptShardError("truncated committed index record")
                        consumed += len(line)
                        if consumed > state["index_bytes"]:
                            raise CorruptShardError("commit ends inside an index record")
                        if stats is not None:
                            stats["verify_index_records"] += 1
                            stats["verify_index_bytes"] += len(line)
                        row = _row_from_line(line, path)
                        ordinal = expected["documents"]
                        required = ("ordinal", "document_id", "source_id", "source_bytes",
                                    "source_sha256", "token_start", "token_count",
                                    "ids_byte_start", "ids_byte_length")
                        if any(key not in row for key in required) or row["ordinal"] != ordinal or row["token_start"] != expected["tokens"]:
                            raise CorruptShardError("noncontiguous or malformed document index")
                        count = row["token_count"]
                        if not isinstance(count, int) or count < 0 or row["ids_byte_start"] != expected["ids_bytes"] or row["ids_byte_length"] != count * width:
                            raise CorruptShardError("invalid token range in document index")
                        if not isinstance(row["source_bytes"], int) or row["source_bytes"] < 0 or not isinstance(row["document_id"], str):
                            raise CorruptShardError("invalid source metadata")
                        if version >= 3:
                            assert off_handle is not None
                            raw = off_handle.read(OFFSET_RECORD_SIZE)
                            if len(raw) != OFFSET_RECORD_SIZE:
                                raise CorruptShardError("truncated fixed-width offset index")
                            if stats is not None:
                                stats["verify_offset_records"] += 1
                                stats["verify_offset_bytes"] += len(raw)
                            index_offset, ids_start, token_start, token_count, source_bytes = _OFFSET_RECORD.unpack(raw)
                            if (index_offset, ids_start, token_start, token_count, source_bytes) != (
                                    before, row["ids_byte_start"], row["token_start"], count, row["source_bytes"]):
                                raise CorruptShardError("fixed-width offset index disagrees with JSONL index")
                        source = {key: row[key] for key in ("ordinal", "document_id", "source_id", "source_bytes", "source_sha256")}
                        chain = _source_step(chain, source)
                        pending.append((row["document_id"], ordinal, before))
                        if len(pending) >= 1000:
                            try: catalog.executemany("INSERT INTO documents VALUES (?,?,?)", pending)
                            except sqlite3.IntegrityError as exc: raise CorruptShardError("duplicate document ID in shard") from exc
                            pending.clear()
                        expected["documents"] += 1
                        expected["tokens"] += count
                        expected["source_bytes"] += row["source_bytes"]
                        expected["ids_bytes"] += count * width
                        if version >= 3: expected["index_off_bytes"] += OFFSET_RECORD_SIZE
                        if offset_mode == "stored":
                            if row.get("offsets_byte_start") != expected["offsets_bytes"] or row.get("offsets_byte_length") != count * 16:
                                raise CorruptShardError("invalid stored-offset range")
                            expected["offsets_bytes"] += count * 16
                        elif row.get("offsets_byte_start") is not None or row.get("offsets_byte_length") is not None:
                            raise CorruptShardError("derived-offset row unexpectedly stores offsets")
                if pending:
                    try: catalog.executemany("INSERT INTO documents VALUES (?,?,?)", pending)
                    except sqlite3.IntegrityError as exc: raise CorruptShardError("duplicate document ID in shard") from exc
                    pending.clear()
                catalog.commit()
            finally:
                if off_handle is not None: off_handle.close()
        if consumed != state["index_bytes"] or any(expected[key] != state.get(key, 0) for key in expected) or chain != state["source_prefix_hash"]:
            raise CorruptShardError("committed index counters or source prefix do not match metadata")
        if version >= 3:
            off_path = stage / "index.off"
            if not off_path.exists() or off_path.stat().st_size != state.get("index_off_bytes", 0):
                raise CorruptShardError("fixed-width offset index length mismatch")
        elif state.get("index_off_bytes", 0) != 0:
            raise CorruptShardError("format v2 state must not claim a fixed-width offset index")
    except sqlite3.DatabaseError as exc:
        raise CorruptShardError("uniqueness catalog is corrupt or unreadable") from exc
    finally:
        if temporary is not None: temporary.cleanup()


def _rebuild_offset_index(stage: Path, state: dict) -> None:
    """Rebuild the derived fixed-width index from the authoritative JSONL index."""
    with (stage / "index.jsonl").open("rb") as source, (stage / "index.off").open("wb") as target:
        consumed = 0
        while consumed < state["index_bytes"]:
            before = consumed
            line = source.readline()
            if not line or not line.endswith(b"\n"):
                raise CorruptShardError("cannot rebuild offset index from a truncated JSONL index")
            consumed += len(line)
            if consumed > state["index_bytes"]:
                raise CorruptShardError("cannot rebuild offset index across a commit boundary")
            row = _row_from_line(line, stage / "index.jsonl")
            target.write(_offset_record(row, before))
        fsync_handle(target)
    if (stage / "index.off").stat().st_size != state["index_off_bytes"]:
        raise RecoveryError("rebuilt offset index length does not match committed state")


def _load_commits(stage: Path, config: dict, *, repair_tail: bool, catalog_path: Path | None = None) -> dict:
    path = stage / "commits.jsonl"
    version = int(config.get("version", 2))
    state = {"sequence": 0, "documents": 0, "tokens": 0, "source_bytes": 0, "ids_bytes": 0,
             "index_bytes": 0, "offsets_bytes": 0, "index_off_bytes": 0,
             "source_prefix_hash": _INITIAL_SOURCE_HASH, "last_document_id": None,
             "commit_hash": _INITIAL_COMMIT_HASH}
    valid_end = 0; invalid_tail = False
    with path.open("rb") as handle:
        while line := handle.readline():
            try: record = json.loads(line.decode("utf-8")); supplied = record.pop("commit_sha256")
            except (UnicodeDecodeError, json.JSONDecodeError, KeyError): invalid_tail = True; break
            if sha256_bytes(canonical_json_bytes(record)) != supplied or record.get("previous_commit_hash") != state["commit_hash"] or record.get("sequence") != state["sequence"] + 1:
                invalid_tail = True; break
            keys = ("documents", "tokens", "source_bytes", "ids_bytes", "index_bytes", "offsets_bytes", "source_prefix_hash", "last_document_id")
            if any(key not in record for key in keys) or any(not isinstance(record[key], int) or record[key] < state[key] for key in ("documents", "tokens", "source_bytes", "ids_bytes", "index_bytes", "offsets_bytes")):
                invalid_tail = True; break
            if version >= 3:
                if "index_off_bytes" not in record or not isinstance(record["index_off_bytes"], int) or record["index_off_bytes"] < state["index_off_bytes"]:
                    invalid_tail = True; break
                if record["index_off_bytes"] != record["documents"] * OFFSET_RECORD_SIZE:
                    invalid_tail = True; break
            else:
                record["index_off_bytes"] = 0
            state = {**record, "commit_hash": supplied}; valid_end += len(line)
    if invalid_tail:
        if not repair_tail: raise CorruptShardError("torn or corrupt commit-log tail")
        with path.open("r+b") as handle: handle.truncate(valid_end); fsync_handle(handle)
    files = [("ids.bin", state["ids_bytes"]), ("index.jsonl", state["index_bytes"]),
             ("offsets.bin", state["offsets_bytes"])]
    if version >= 3: files.insert(2, ("index.off", state["index_off_bytes"]))
    for name, length in files:
        candidate = stage / name
        if length == 0 and name == "offsets.bin" and config["offset_mode"] != "stored": continue
        if name == "index.off" and version >= 3:
            # Derived structure: a missing/short file is rebuilt below.
            if not candidate.exists() or candidate.stat().st_size < length:
                if not repair_tail: raise RecoveryError("committed index.off is missing or shorter than its commit")
                continue
            if repair_tail and candidate.stat().st_size != length:
                with candidate.open("r+b") as handle: handle.truncate(length); fsync_handle(handle)
            continue
        if not candidate.exists() or candidate.stat().st_size < length:
            raise RecoveryError(f"committed {name} is missing or shorter than its commit")
        if repair_tail and candidate.stat().st_size != length:
            with candidate.open("r+b") as handle: handle.truncate(length); fsync_handle(handle)
    if version >= 3:
        offset_path = stage / "index.off"
        if not offset_path.exists() or offset_path.stat().st_size != state["index_off_bytes"]:
            if not repair_tail: raise RecoveryError("fixed-width offset index is missing or truncated")
            _rebuild_offset_index(stage, state)
    width = 2 if config["token_dtype"] == "uint16_le" else 4
    _validate_index(stage, state, width, config["offset_mode"], version=version, uniqueness_db=catalog_path)
    return state


class CallbackSink:
    """No-retention output mode for downstream consumers."""
    def __init__(self, callback: Callable[[SourceDocument, list[int], list[tuple[int, int]]], None]): self.callback = callback; self.documents = self.tokens = self.source_bytes = 0
    def write(self, document: SourceDocument, ids: list[int], offsets: list[tuple[int, int]]) -> None:
        self.callback(document, ids, offsets); self.documents += 1; self.tokens += len(ids); self.source_bytes += len(document.data)
    def close(self) -> dict: return {"mode": "callback", "documents": self.documents, "tokens": self.tokens, "source_bytes": self.source_bytes}


class TokenShardWriter:
    """Directory-staged token writer with source-verified resume and commit log."""
    def __init__(self, directory: str | Path, shard_id: str, tokenizer, *, offset_mode: str = "derived", include_offsets: bool | None = None,
                 commit_every_documents: int = 1, commit_every_bytes: int | None = None, resume: bool = False,
                 reclaim_stale_lock: bool = False, failpoint: str | None = None):
        if include_offsets is not None: offset_mode = "stored" if include_offsets else "derived"
        if offset_mode not in ("derived", "stored"): raise InvalidShardConfiguration("offset mode must be 'derived' or 'stored'")
        if not isinstance(commit_every_documents, int) or commit_every_documents < 1: raise InvalidShardConfiguration("commit interval must be positive")
        if commit_every_bytes is not None and (not isinstance(commit_every_bytes, int) or commit_every_bytes < 1): raise InvalidShardConfiguration("commit byte interval must be positive")
        self.directory = Path(directory); self.directory.mkdir(parents=True, exist_ok=True); self.shard_id = validate_shard_id(shard_id); self.tokenizer = tokenizer
        self.dtype, self.width = token_dtype(tokenizer.max_token_id); self.offset_mode = offset_mode; self.commit_every_documents = commit_every_documents; self.commit_every_bytes = commit_every_bytes; self.failpoint = failpoint
        self.stage = self.directory / f"{self.shard_id}.stage"; self.published = self.directory / self.shard_id; self.lock = ShardLock(self.directory / f".{self.shard_id}.lock"); self.lock.acquire(reclaim_stale=reclaim_stale_lock); self._closed = False
        self._catalog_path = self.stage / "catalog.sqlite"
        self._catalog: sqlite3.Connection | None = None
        self._resume_index_handle = None
        self._resume_source_hash = _INITIAL_SOURCE_HASH
        self.stats = {"resume_index_records_read": 0, "resume_index_bytes_read": 0}
        self._resume_fail_armed = False
        try:
            if self.published.exists(): raise ExistingShardError(f"published shard already exists: {self.published}")
            if resume:
                if not self.stage.is_dir(): raise IncompleteShardError("resume requires an existing staging directory")
                self.config = _small_json(self.stage / "stage.json")
                if int(self.config.get("version", 0)) != FORMAT_VERSION:
                    raise UnsupportedFormatError("resume requires a format v3 staging directory; use recover_shard for v2")
                self._check_config()
                self._delete_catalog()
                self.state = _load_commits(self.stage, self.config, repair_tail=True, catalog_path=self._catalog_path)
                self._resume_needed = self.state["documents"]; self._verified_prefix = 0
                self._resume_fail_armed = self._resume_needed > 0
                if self._resume_needed:
                    self._resume_index_handle = (self.stage / "index.jsonl").open("rb")
            else:
                if self.stage.exists(): raise ExistingShardError(f"staging directory already exists: {self.stage}; recover or resume explicitly")
                self.stage.mkdir(); self.config = self._config(); atomic_write_bytes(self.stage / "stage.json", canonical_json_bytes(self.config))
                for name in _FILES_V3: (self.stage / name).touch()
                if self.offset_mode == "stored": (self.stage / "offsets.bin").touch()
                self.state = {"sequence": 0, "documents": 0, "tokens": 0, "source_bytes": 0, "ids_bytes": 0, "index_bytes": 0, "offsets_bytes": 0, "index_off_bytes": 0, "source_prefix_hash": _INITIAL_SOURCE_HASH, "last_document_id": None, "commit_hash": _INITIAL_COMMIT_HASH}; self._resume_needed = self._verified_prefix = 0
            self._catalog = self._open_catalog()
            self.ids_handle = (self.stage / "ids.bin").open("ab"); self.index_handle = (self.stage / "index.jsonl").open("ab"); self.offsets_handle = (self.stage / "offsets.bin").open("ab") if self.offset_mode == "stored" else None; self.index_off_handle = (self.stage / "index.off").open("ab"); self.commit_handle = (self.stage / "commits.jsonl").open("ab")
            self._active = dict(self.state); self._pending_documents = 0; self._pending_bytes = 0
        except BaseException:
            if self._catalog is not None:
                try: self._catalog.close()
                except Exception: pass
                self._catalog = None
            if self._resume_index_handle is not None:
                try: self._resume_index_handle.close()
                except Exception: pass
                self._resume_index_handle = None
            self.lock.release(); raise

    def _config(self) -> dict:
        return {"format": "mink_token_shard", "version": FORMAT_VERSION, "tokenizer_hash": self.tokenizer.tokenizer_hash(), "vocab_size": self.tokenizer.vocab_size, "max_token_id": self.tokenizer.max_token_id, "token_dtype": self.dtype, "byte_order": "little", "special_tokens": self.tokenizer.special_tokens, "offset_mode": self.offset_mode, "index_format": "jsonl-v1", "offset_index": "fixed32-v1"}

    def _check_config(self) -> None:
        if self.config != self._config(): raise SourceMismatchError("staged shard configuration does not match this tokenizer or writer settings")

    def _open_catalog(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self._catalog_path), timeout=30)
        connection.execute("PRAGMA journal_mode=DELETE")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("PRAGMA cache_size=-8192")
        connection.execute("CREATE TABLE IF NOT EXISTS documents(document_id TEXT PRIMARY KEY, ordinal INTEGER NOT NULL, index_offset INTEGER NOT NULL)")
        connection.commit()
        return connection

    def _delete_catalog(self) -> None:
        for suffix in ("", "-journal", "-wal", "-shm"):
            (self.stage / f"catalog.sqlite{suffix}").unlink(missing_ok=True)

    @property
    def committed_documents(self) -> int: return self.state["documents"]

    def _fail(self, point: str) -> None:
        if self.failpoint == point: os._exit(86)

    def verify_source_prefix(self, document: SourceDocument, ordinal: int) -> None:
        """Sequentially verify one committed source document against the index."""
        if ordinal >= self._resume_needed: return
        if ordinal != self._verified_prefix:
            raise SourceMismatchError("source prefix was not replayed in original order")
        if self._resume_index_handle is None:
            raise SourceMismatchError("source prefix index cursor is not open")
        line = self._resume_index_handle.readline()
        if not line:
            raise SourceMismatchError("source prefix is shorter than committed shard prefix")
        self.stats["resume_index_records_read"] += 1
        self.stats["resume_index_bytes_read"] += len(line)
        found = _row_from_line(line, self.stage / "index.jsonl")
        expected = _source_record(document, ordinal)
        if found.get("ordinal") != ordinal or any(found.get(key) != value for key, value in expected.items()):
            raise SourceMismatchError(f"source mismatch at committed document {ordinal}")
        source = {key: found[key] for key in ("ordinal", "document_id", "source_id", "source_bytes", "source_sha256")}
        self._resume_source_hash = _source_step(self._resume_source_hash, source)
        self._verified_prefix += 1
        if self._verified_prefix == self._resume_needed:
            if self._resume_source_hash != self.state["source_prefix_hash"]:
                raise SourceMismatchError("replayed source prefix does not match the committed prefix hash")
            self._resume_index_handle.close(); self._resume_index_handle = None
            self._fail("resume_after_verify")

    @staticmethod
    def _valid_offset(offset: tuple[int, int], data_len: int) -> bool:
        start, end = offset
        if start == -1 and end == -1: return True
        return 0 <= start < end <= data_len

    def _partial_exit(self, point: str, target, data: bytes) -> None:
        if self.failpoint != point: return
        chunk = data[:max(1, len(data) // 2)]
        if hasattr(target, "write"):
            target.write(chunk); target.flush()
        else:
            with Path(target).open("wb") as handle: handle.write(chunk)
        os._exit(86)

    def write(self, document: SourceDocument, ids: list[int], offsets: list[tuple[int, int]]) -> None:
        if self._closed: raise RuntimeError("writer is closed")
        if self._verified_prefix < self._resume_needed: raise SourceMismatchError("resume requires replay and verification of the complete committed source prefix")
        if self._resume_fail_armed:
            self._resume_fail_armed = False; self._fail("resume_before_write")
        source = _source_record(document, self._active["documents"])
        index_offset = self._active["index_bytes"]
        assert self._catalog is not None
        try:
            self._catalog.execute("INSERT INTO documents(document_id, ordinal, index_offset) VALUES (?,?,?)",
                                  (document.document_id, self._active["documents"], index_offset))
        except sqlite3.IntegrityError as exc:
            raise SourceMismatchError(f"duplicate document ID: {document.document_id!r}") from exc
        try:
            if any(not 0 <= token_id < self.tokenizer.vocab_size for token_id in ids): raise ValueError("token ID lies outside tokenizer vocabulary")
            if len(ids) != len(offsets) or any(not self._valid_offset(off, len(document.data)) for off in offsets): raise ValueError("token offsets are invalid")
            if self.offset_mode == "derived" and _derive_offsets(ids, self.tokenizer, len(document.data)) != offsets: raise ValueError("derived offsets do not match tokenizer offsets")
            encoded_ids = _pack_ids(ids, self.width); encoded_offsets = _offset_bytes(offsets) if self.offset_mode == "stored" else b""
            self._fail("before_ids")
            self._partial_exit("partial_ids", self.ids_handle, encoded_ids)
            self.ids_handle.write(encoded_ids); self._fail("after_ids")
            self.ids_handle.flush(); self._fail("after_ids_flush")
            if self.offsets_handle:
                self._partial_exit("partial_offsets", self.offsets_handle, encoded_offsets)
                self.offsets_handle.write(encoded_offsets); self._fail("after_offsets")
            row = source | {"token_start": self._active["tokens"], "token_count": len(ids), "ids_byte_start": self._active["ids_bytes"], "ids_byte_length": len(encoded_ids), "offsets_byte_start": self._active["offsets_bytes"] if self.offset_mode == "stored" else None, "offsets_byte_length": len(encoded_offsets) if self.offset_mode == "stored" else None}
            line = _line_bytes(row); self._fail("before_index")
            self._partial_exit("partial_index", self.index_handle, line)
            self.index_handle.write(line); self._fail("during_index")
            self.index_handle.flush(); self._fail("after_index")
            self.index_off_handle.write(_offset_record(row, index_offset)); self._fail("after_index_off")
            self.index_off_handle.flush()
            self._active["documents"] += 1; self._active["tokens"] += len(ids); self._active["source_bytes"] += len(document.data); self._active["ids_bytes"] += len(encoded_ids); self._active["index_bytes"] += len(line); self._active["index_off_bytes"] += OFFSET_RECORD_SIZE; self._active["offsets_bytes"] += len(encoded_offsets); self._active["source_prefix_hash"] = _source_step(self._active["source_prefix_hash"], source); self._active["last_document_id"] = document.document_id; self._pending_documents += 1; self._pending_bytes += len(encoded_ids) + len(encoded_offsets) + len(line) + OFFSET_RECORD_SIZE
            if self._pending_documents >= self.commit_every_documents or (self.commit_every_bytes is not None and self._pending_bytes >= self.commit_every_bytes): self.commit()
        except BaseException:
            try:
                self._catalog.execute("DELETE FROM documents WHERE document_id=?", (document.document_id,))
            except sqlite3.DatabaseError:
                pass
            raise

    def commit(self) -> None:
        if not self._pending_documents: return
        self._fail("before_data_sync"); fsync_handle(self.ids_handle); fsync_handle(self.index_handle); fsync_handle(self.index_off_handle)
        if self.offsets_handle: fsync_handle(self.offsets_handle)
        self._fail("after_data_sync")
        record = {key: self._active[key] for key in ("documents", "tokens", "source_bytes", "ids_bytes", "index_bytes", "offsets_bytes", "index_off_bytes", "source_prefix_hash", "last_document_id")}
        record |= {"record_version": 2, "sequence": self.state["sequence"] + 1, "previous_commit_hash": self.state["commit_hash"]}; record["commit_sha256"] = sha256_bytes(canonical_json_bytes(record))
        line = _line_bytes(record); self._fail("before_commit_append")
        self._partial_exit("partial_commit", self.commit_handle, line)
        self.commit_handle.write(line); self._fail("during_commit"); fsync_handle(self.commit_handle); self._fail("after_commit")
        self.state = {**record, "commit_hash": record["commit_sha256"]}; self._pending_documents = self._pending_bytes = 0
        assert self._catalog is not None
        self._catalog.commit()

    def _close_handles(self) -> None:
        for handle in (self.ids_handle, self.index_handle, self.index_off_handle, self.offsets_handle, self.commit_handle):
            if handle and not handle.closed: handle.close()
        if self._resume_index_handle is not None and not self._resume_index_handle.closed:
            self._resume_index_handle.close()
        self._resume_index_handle = None

    def close(self) -> dict:
        if self._closed: raise RuntimeError("writer is already closed")
        try:
            self.commit(); self._close_handles()
            if self._catalog is not None:
                self._catalog.close(); self._catalog = None
            self._delete_catalog()
            _validate_index(self.stage, self.state, self.width, self.offset_mode, version=FORMAT_VERSION)
            files = {name: hash_file_streaming(self.stage / name) for name in _FILES_V3}
            if self.offset_mode == "stored": files["offsets.bin"] = hash_file_streaming(self.stage / "offsets.bin")
            manifest = self.config | {"completed": True, "documents": self.state["documents"], "tokens": self.state["tokens"], "source_bytes": self.state["source_bytes"], "ids_bytes": self.state["ids_bytes"], "index_bytes": self.state["index_bytes"], "offsets_bytes": self.state["offsets_bytes"], "index_off_bytes": self.state["index_off_bytes"], "commit_sequence": self.state["sequence"], "source_prefix_hash": self.state["source_prefix_hash"], "files": files}
            self._fail("during_manifest")
            self._partial_exit("partial_manifest", self.stage / "manifest.json", canonical_json_bytes(manifest))
            atomic_write_bytes(self.stage / "manifest.json", canonical_json_bytes(manifest), overwrite=True); self._fail("after_manifest")
            seal = {"format": "mink_token_shard_seal", "version": 1, "manifest_sha256": hash_file_streaming(self.stage / "manifest.json"), "files": files}; seal["seal_sha256"] = sha256_bytes(canonical_json_bytes(seal)); self._fail("during_seal")
            self._partial_exit("partial_seal", self.stage / "SEAL", canonical_json_bytes(seal))
            atomic_write_bytes(self.stage / "SEAL", canonical_json_bytes(seal), overwrite=True); self._fail("after_seal")
            self._fail("before_publish"); os.replace(self.stage, self.published); self._fail("after_publish"); self._closed = True; TokenShardReader(self.directory, self.shard_id, self.tokenizer).verify(); return manifest
        finally:
            self._close_handles()
            if self._catalog is not None:
                try: self._catalog.close()
                except Exception: pass
                self._catalog = None
            self.lock.release()

    def abandon(self) -> None:
        if self._catalog is not None:
            try: self._catalog.rollback()
            except Exception: pass
            self._catalog.close(); self._catalog = None
        self._close_handles(); self._closed = True; self.lock.release()


def _derive_offsets(ids: list[int], tokenizer, source_bytes: int) -> list[tuple[int, int]]:
    offsets: list[tuple[int, int]] = []; cursor = 0
    for token_id in ids:
        index = token_id - BYTE_OFFSET
        if not 0 <= index < len(tokenizer.pieces): raise ValueError("raw byte shards cannot contain special or unknown token IDs")
        end = cursor + len(tokenizer.pieces[index]); offsets.append((cursor, end)); cursor = end
    if cursor != source_bytes: raise ValueError("token pieces do not reconstruct source-byte length")
    return offsets


class TokenShardReader:
    """Two-pass verifier/reader.

    The first read (``get_document`` or ``iter_documents``) on a new reader
    performs a full verification pass: the manifest/SEAL are checked and every
    shard file is hashed.  After that, format v3 ordinal lookup is O(1) in the
    number of documents: one fixed-width ``index.off`` record plus one JSONL
    metadata line.  Calling ``verify()`` explicitly always re-verifies.
    """
    def __init__(self, directory: str | Path, shard_id: str, tokenizer=None):
        self.directory = Path(directory); self.shard_id = validate_shard_id(shard_id); self.path = self.directory / self.shard_id; self.tokenizer = tokenizer
        self.manifest = _small_json(self.path / "manifest.json"); self._verified = False
        self._temp_offset_dir: Path | None = None
        self._temp_offset_path: Path | None = None
        self._offset_index_built = 0
        self.stats = {"index_records_read": 0, "index_bytes_read": 0, "offset_records_read": 0,
                      "offset_bytes_read": 0, "id_bytes_read": 0, "offset_data_bytes_read": 0,
                      "offset_index_build_records": 0, "verify_calls": 0,
                      "verify_file_bytes_hashed": 0, "verify_index_records": 0,
                      "verify_index_bytes": 0, "verify_offset_records": 0,
                      "verify_offset_bytes": 0}

    def reset_stats(self) -> None:
        for key in self.stats: self.stats[key] = 0

    @property
    def verified(self) -> bool:
        """Whether a full verification pass has completed for this reader."""
        return self._verified

    @property
    def version(self) -> int:
        try:
            return int(self.manifest.get("version", 0))
        except (TypeError, ValueError):
            return -1

    def verify(self) -> None:
        version = self.version
        if self.manifest.get("format") != "mink_token_shard" or version not in SUPPORTED_READ_VERSIONS or not self.manifest.get("completed"):
            raise UnsupportedFormatError("unsupported or incomplete shard format")
        self.stats["verify_calls"] += 1
        required = ("documents", "tokens", "source_bytes", "ids_bytes", "index_bytes",
                    "offsets_bytes", "commit_sequence", "source_prefix_hash", "files",
                    "token_dtype", "byte_order", "offset_mode", "special_tokens")
        missing = [key for key in required if key not in self.manifest]
        if missing:
            raise CorruptShardError(f"manifest is missing required fields: {', '.join(missing)}")
        if not isinstance(self.manifest["files"], dict):
            raise CorruptShardError("manifest files field is not an object")
        expected_files = set(_FILES_V3 if version >= 3 else _FILES_V2)
        if self.manifest.get("offset_mode") == "stored": expected_files.add("offsets.bin")
        missing_files = expected_files - set(self.manifest["files"])
        if missing_files:
            raise CorruptShardError(f"manifest omits required file hashes: {', '.join(sorted(missing_files))}")
        if self.manifest.get("offset_mode") not in ("derived", "stored") or self.manifest.get("token_dtype") not in ("uint16_le", "uint32_le") or self.manifest.get("byte_order") != "little":
            raise CorruptShardError("unsupported shard encoding")
        if version >= 3 and not isinstance(self.manifest.get("index_off_bytes"), int):
            raise CorruptShardError("format v3 manifest is missing index_off_bytes")
        if self.tokenizer is not None and self.tokenizer.tokenizer_hash() != self.manifest.get("tokenizer_hash"):
            raise SourceMismatchError("reader tokenizer does not match shard tokenizer hash")
        seal = _small_json(self.path / "SEAL"); supplied = seal.pop("seal_sha256", None)
        if supplied != sha256_bytes(canonical_json_bytes(seal)) or seal.get("manifest_sha256") != hash_file_streaming(self.path / "manifest.json") or seal.get("files") != self.manifest.get("files"):
            raise CorruptShardError("invalid shard seal")
        allowed = set((_FILES_V3 if version >= 3 else _FILES_V2) + ("offsets.bin",))
        for name, digest in self.manifest["files"].items():
            try:
                actual = hash_file_streaming(self.path / name)
            except OSError as exc:
                raise CorruptShardError(f"missing shard file: {name}") from exc
            if name not in allowed or actual != digest:
                raise CorruptShardError(f"checksum mismatch: {name}")
            self.stats["verify_file_bytes_hashed"] += (self.path / name).stat().st_size
        state = {"sequence": self.manifest["commit_sequence"], "documents": self.manifest["documents"], "tokens": self.manifest["tokens"], "source_bytes": self.manifest["source_bytes"], "ids_bytes": self.manifest["ids_bytes"], "index_bytes": self.manifest["index_bytes"], "offsets_bytes": self.manifest["offsets_bytes"], "index_off_bytes": self.manifest.get("index_off_bytes", 0), "source_prefix_hash": self.manifest["source_prefix_hash"], "last_document_id": None, "commit_hash": ""}
        width = 2 if self.manifest["token_dtype"] == "uint16_le" else 4
        _validate_index(self.path, state, width, self.manifest["offset_mode"], version=version,
                        stats=self.stats)
        if (self.path / "ids.bin").stat().st_size != state["ids_bytes"] or (self.path / "index.jsonl").stat().st_size != state["index_bytes"] or (self.manifest["offset_mode"] == "stored" and (self.path / "offsets.bin").stat().st_size != state["offsets_bytes"]):
            raise CorruptShardError("final shard length mismatch")
        if version >= 3 and (self.path / "index.off").stat().st_size != state["index_off_bytes"]:
            raise CorruptShardError("fixed-width offset index length mismatch")
        self._verified = True

    def _read_index_line(self, handle) -> bytes:
        line = handle.readline()
        if line:
            self.stats["index_records_read"] += 1
            self.stats["index_bytes_read"] += len(line)
        return line

    def _rows(self) -> Iterator[dict]:
        with (self.path / "index.jsonl").open("rb") as handle:
            while line := self._read_index_line(handle):
                yield _row_from_line(line, self.path / "index.jsonl")

    def _decode(self, row: dict) -> tuple[dict, list[int], list[tuple[int, int]]]:
        width = 2 if self.manifest["token_dtype"] == "uint16_le" else 4; count = row["token_count"]
        with (self.path / "ids.bin").open("rb") as handle:
            handle.seek(row["ids_byte_start"]); data = handle.read(row["ids_byte_length"])
        if len(data) != count * width: raise CorruptShardError("truncated token range")
        self.stats["id_bytes_read"] += len(data)
        ids = list(struct.unpack("<" + ("H" if width == 2 else "I") * count, data))
        if self.manifest["offset_mode"] == "stored":
            with (self.path / "offsets.bin").open("rb") as handle:
                handle.seek(row["offsets_byte_start"]); data = handle.read(row["offsets_byte_length"])
            if len(data) != count * 16: raise CorruptShardError("truncated offset range")
            self.stats["offset_data_bytes_read"] += len(data)
            offsets = _unpack_offsets(data, count)
        else:
            if self.tokenizer is None: raise InvalidShardConfiguration("derived offsets require the matching tokenizer")
            offsets = _derive_offsets(ids, self.tokenizer, row["source_bytes"])
        return row, ids, offsets

    def iter_documents(self) -> Iterator[tuple[dict, list[int], list[tuple[int, int]]]]:
        if not self._verified: self.verify()
        for row in self._rows(): yield self._decode(row)

    def _offset_index(self) -> Path:
        if self.version >= 3:
            path = self.path / "index.off"
            if not path.exists() or path.stat().st_size != self.manifest["documents"] * OFFSET_RECORD_SIZE:
                raise CorruptShardError("fixed-width offset index is missing or truncated")
            return path
        if self._temp_offset_path is not None:
            return self._temp_offset_path
        # Legacy v2 compatibility: build a temporary fixed-width index once.
        # The published shard is never modified.
        directory = Path(tempfile.mkdtemp(prefix="mink-offset-"))
        path = directory / "index.off"
        with (self.path / "index.jsonl").open("rb") as source, path.open("wb") as target:
            offset = 0
            while line := source.readline():
                row = _row_from_line(line, self.path / "index.jsonl")
                target.write(_OFFSET_RECORD.pack(offset, row["ids_byte_start"], row["token_start"], row["token_count"], row["source_bytes"]))
                offset += len(line); self._offset_index_built += 1
            fsync_handle(target)
        self.stats["offset_index_build_records"] = self._offset_index_built
        self._temp_offset_dir = directory; self._temp_offset_path = path
        weakref.finalize(self, shutil.rmtree, directory, True)
        return path

    def get_document(self, ordinal: int) -> tuple[dict, list[int], list[tuple[int, int]]]:
        if not isinstance(ordinal, int) or ordinal < 0: raise IndexError("document ordinal must be nonnegative")
        if not self._verified: self.verify()
        if ordinal >= self.manifest["documents"]: raise IndexError("document ordinal is outside the shard")
        path = self._offset_index()
        with path.open("rb") as handle:
            handle.seek(ordinal * OFFSET_RECORD_SIZE); raw = handle.read(OFFSET_RECORD_SIZE)
        if len(raw) != OFFSET_RECORD_SIZE: raise CorruptShardError("truncated fixed-width offset record")
        self.stats["offset_records_read"] += 1; self.stats["offset_bytes_read"] += len(raw)
        index_offset, ids_start, token_start, token_count, source_bytes = _OFFSET_RECORD.unpack(raw)
        if not 0 <= index_offset < self.manifest["index_bytes"]: raise CorruptShardError("offset index points outside the JSONL index")
        with (self.path / "index.jsonl").open("rb") as handle:
            handle.seek(index_offset); line = handle.readline()
        if not line: raise CorruptShardError("offset index points at a missing JSONL record")
        self.stats["index_records_read"] += 1; self.stats["index_bytes_read"] += len(line)
        row = _row_from_line(line, self.path / "index.jsonl")
        if (row.get("ordinal") != ordinal or row.get("ids_byte_start") != ids_start or row.get("token_start") != token_start or row.get("token_count") != token_count or row.get("source_bytes") != source_bytes):
            raise CorruptShardError("fixed-width offset index disagrees with JSONL index")
        return self._decode(row)

    def close(self) -> None:
        if self._temp_offset_dir is not None:
            shutil.rmtree(self._temp_offset_dir, ignore_errors=True)
            self._temp_offset_dir = None; self._temp_offset_path = None


def _legacy_read(directory: Path, shard_id: str) -> Iterator[tuple[dict, list[int], list[tuple[int, int]]]]:
    base = directory / shard_id; manifest = _small_json(base.with_suffix(".manifest.json"))
    if manifest.get("format") != "mink_token_shard" or manifest.get("version") != 1 or not manifest.get("completed"): raise UnsupportedFormatError("unsupported legacy shard")
    width = 2 if manifest.get("token_dtype") == "uint16_le" else 4 if manifest.get("token_dtype") == "uint32_le" else None
    if width is None: raise CorruptShardError("unsupported legacy dtype")
    ids_path, index_path, offsets_path = base.with_suffix(".ids"), base.with_suffix(".index.jsonl"), base.with_suffix(".offsets")
    if hash_file_streaming(ids_path) != manifest.get("ids_sha256") or hash_file_streaming(index_path) != manifest.get("index_sha256"): raise CorruptShardError("legacy checksum mismatch")
    if manifest.get("include_offsets") and hash_file_streaming(offsets_path) != manifest.get("offsets_sha256"): raise CorruptShardError("legacy offset checksum mismatch")
    with index_path.open("rb") as index:
        while line := index.readline():
            row = _row_from_line(line, index_path); count = row["token_count"]
            with ids_path.open("rb") as ids_file: ids_file.seek(row["ids_byte_start"]); raw = ids_file.read(row["ids_byte_length"])
            if len(raw) != count * width: raise CorruptShardError("truncated legacy IDs")
            ids = list(struct.unpack("<" + ("H" if width == 2 else "I") * count, raw)); offsets: list[tuple[int, int]] = []
            if manifest.get("include_offsets"):
                with offsets_path.open("rb") as off_file: off_file.seek(row["offsets_byte_start"]); raw = off_file.read(row["offsets_byte_length"])
                if len(raw) != count * 16: raise CorruptShardError("truncated legacy offsets")
                offsets = [struct.unpack_from("<QQ", raw, i * 16) for i in range(count)]
            yield row, ids, offsets


def recover_shard(directory: str | Path, shard_id: str, *, reclaim_stale_lock: bool = False,
                  tokenizer=None, failpoint: str | None = None) -> Path:
    directory = Path(directory); shard_id = validate_shard_id(shard_id); published, stage = directory / shard_id, directory / f"{shard_id}.stage"; lock = ShardLock(directory / f".{shard_id}.lock"); lock.acquire(reclaim_stale=reclaim_stale_lock)

    def fail(point: str) -> None:
        if failpoint == point: os._exit(87)

    try:
        if published.exists(): TokenShardReader(directory, shard_id, tokenizer).verify(); return published
        if not stage.is_dir(): raise IncompleteShardError("no staging or published shard exists")
        if (stage / "SEAL").exists():
            fail("recovery_before_verify")
            temporary = directory / f"recovercheck_{shard_id}"; stage.replace(temporary)
            try: TokenShardReader(directory, temporary.name, tokenizer).verify()
            finally: temporary.replace(stage)
            fail("recovery_before_publish"); os.replace(stage, published); fail("recovery_after_publish")
            TokenShardReader(directory, shard_id, tokenizer).verify(); return published
        config = _small_json(stage / "stage.json"); fail("recovery_before_truncate")
        _load_commits(stage, config, repair_tail=True); fail("recovery_after_truncate")
        return stage
    finally: lock.release()


def encode_documents(documents: Iterable[SourceDocument], tokenizer, sink: TokenSink, *, max_document_bytes: int | None = None) -> dict:
    """Encode independent documents, verifying the durable source prefix on resume."""
    processed = verified = 0
    initial_committed = sink.committed_documents if isinstance(sink, TokenShardWriter) else 0
    for ordinal, document in enumerate(documents):
        if max_document_bytes is not None and len(document.data) > max_document_bytes: raise ValueError(f"document {document.document_id!r} exceeds configured atomic-document limit")
        if isinstance(sink, TokenShardWriter) and ordinal < initial_committed:
            sink.verify_source_prefix(document, ordinal); verified += 1; continue
        encoded = tokenizer.encode_bytes(document.data); sink.write(document, encoded.ids, encoded.offsets); processed += 1
    if isinstance(sink, TokenShardWriter) and verified != initial_committed: raise SourceMismatchError("source ended before the complete committed prefix was replayed")
    return {"processed_documents": processed, "verified_resume_documents": verified, "sink": sink.close()}


def read_shard(directory: str | Path, shard_id: str, tokenizer=None) -> Iterator[tuple[dict, list[int], list[tuple[int, int]]]]:
    directory = Path(directory); validate_shard_id(shard_id)
    if (directory / shard_id / "manifest.json").exists(): yield from TokenShardReader(directory, shard_id, tokenizer).iter_documents()
    else: yield from _legacy_read(directory, shard_id)


def migrate_shard_v2_to_v3(source_directory: str | Path, shard_id: str, destination_directory: str | Path, *,
                           tokenizer=None) -> Path:
    """Create a format-v3 copy of a published v2 shard without touching the source."""
    source_directory = Path(source_directory); destination_directory = Path(destination_directory)
    shard_id = validate_shard_id(shard_id)
    source = source_directory / shard_id
    target = destination_directory / shard_id
    stage = destination_directory / f"{shard_id}.migrate.stage"
    if target.exists(): raise ExistingShardError(f"migration target already exists: {target}")
    if stage.exists(): raise ExistingShardError(f"migration staging directory already exists: {stage}")
    reader = TokenShardReader(source_directory, shard_id, tokenizer); reader.verify()
    if reader.version != 2: raise UnsupportedFormatError("migration source must be format v2")
    manifest = reader.manifest
    destination_directory.mkdir(parents=True, exist_ok=True); stage.mkdir()
    for name in _FILES_V2:
        shutil.copyfile(source / name, stage / name)
    if manifest.get("offset_mode") == "stored":
        shutil.copyfile(source / "offsets.bin", stage / "offsets.bin")
    with (source / "index.jsonl").open("rb") as index, (stage / "index.off").open("wb") as offsets:
        offset = 0; last_document_id = None
        while line := index.readline():
            row = _row_from_line(line, source / "index.jsonl")
            offsets.write(_offset_record(row, offset)); offset += len(line); last_document_id = row["document_id"]
        fsync_handle(offsets)
    config = {key: manifest[key] for key in ("format", "tokenizer_hash", "vocab_size", "max_token_id",
                                             "token_dtype", "byte_order", "special_tokens", "offset_mode")}
    config |= {"version": FORMAT_VERSION, "index_format": "jsonl-v1", "offset_index": "fixed32-v1"}
    atomic_write_bytes(stage / "stage.json", canonical_json_bytes(config))
    state = {"documents": manifest["documents"], "tokens": manifest["tokens"], "source_bytes": manifest["source_bytes"],
             "ids_bytes": manifest["ids_bytes"], "index_bytes": manifest["index_bytes"],
             "offsets_bytes": manifest["offsets_bytes"], "index_off_bytes": manifest["documents"] * OFFSET_RECORD_SIZE,
             "source_prefix_hash": manifest["source_prefix_hash"], "last_document_id": last_document_id}
    if manifest["documents"]:
        record = {**state, "record_version": 2, "sequence": 1, "previous_commit_hash": _INITIAL_COMMIT_HASH}
        record["commit_sha256"] = sha256_bytes(canonical_json_bytes(record))
        with (stage / "commits.jsonl").open("wb") as handle:
            handle.write(_line_bytes(record)); fsync_handle(handle)
        commit_sequence = 1
    else:
        (stage / "commits.jsonl").touch(); commit_sequence = 0
    files = {name: hash_file_streaming(stage / name) for name in _FILES_V3}
    if config["offset_mode"] == "stored": files["offsets.bin"] = hash_file_streaming(stage / "offsets.bin")
    new_manifest = config | {"completed": True, **state, "commit_sequence": commit_sequence, "files": files}
    atomic_write_bytes(stage / "manifest.json", canonical_json_bytes(new_manifest))
    seal = {"format": "mink_token_shard_seal", "version": 1, "manifest_sha256": hash_file_streaming(stage / "manifest.json"), "files": files}
    seal["seal_sha256"] = sha256_bytes(canonical_json_bytes(seal)); atomic_write_bytes(stage / "SEAL", canonical_json_bytes(seal))
    os.replace(stage, target)
    TokenShardReader(destination_directory, shard_id, tokenizer).verify()
    return target
