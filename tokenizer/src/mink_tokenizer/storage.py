"""Small, dependency-free primitives for MINK durable storage."""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import tempfile
from pathlib import Path
from typing import Any


class StorageError(RuntimeError): pass
class CorruptShardError(StorageError): pass
class IncompleteShardError(StorageError): pass
class UnsupportedFormatError(StorageError): pass
class SourceMismatchError(StorageError): pass
class LockContentionError(StorageError): pass
class ExistingShardError(StorageError): pass
class RecoveryError(StorageError): pass
class InvalidShardConfiguration(StorageError): pass


_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def validate_shard_id(shard_id: str) -> str:
    if not isinstance(shard_id, str) or not _ID.fullmatch(shard_id):
        raise InvalidShardConfiguration("shard ID must match [A-Za-z0-9_-]{1,128}")
    if shard_id.upper() in _WINDOWS_RESERVED:
        raise InvalidShardConfiguration("shard ID is a Windows reserved device name")
    return shard_id


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def hash_file_streaming(path: str | Path, block_size: int = 1 << 20) -> str:
    if not isinstance(block_size, int) or block_size < 4096 or block_size > 64 << 20:
        raise InvalidShardConfiguration("hash block size must be an integer from 4 KiB to 64 MiB")
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block: break
            digest.update(block)
    return digest.hexdigest()


def fsync_handle(handle) -> None:
    handle.flush(); os.fsync(handle.fileno())


def atomic_write_bytes(path: str | Path, data: bytes, *, overwrite: bool = False) -> None:
    target = Path(path); target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not overwrite: raise ExistingShardError(f"refusing to overwrite existing file: {target}")
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data); fsync_handle(handle)
        if target.exists() and not overwrite: raise ExistingShardError(f"refusing to overwrite existing file: {target}")
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


class ShardLock:
    """Cross-process writer lease backed by an operating-system file lock.

    The payload (PID/host) is diagnostic only.  Ownership is decided by the
    kernel, so a crashed writer releases its lease automatically and a reused
    PID can never be mistaken for the previous owner.  The lock file is kept
    after release; deleting it while another writer may have it open would
    break the inode-based lease on POSIX and is unsupported.

    ``reclaim_stale`` is retained as a compatibility keyword.  It is no longer
    needed for correctness: the OS lock is always reclaimed when the owning
    process exits.
    """
    _PAYLOAD_SLOT = 512

    def __init__(self, path: Path):
        self.path = Path(path); self._owned = False; self._handle = None

    @staticmethod
    def _owner_is_definitely_dead(payload: dict) -> bool:
        """Diagnostic helper retained for compatibility with older callers."""
        if payload.get("host") != socket.gethostname() or not isinstance(payload.get("pid"), int): return False
        try: os.kill(payload["pid"], 0)
        except ProcessLookupError: return True
        except OSError as e:
            if getattr(e, "winerror", None) == 87: return True
            return False
        except PermissionError: return False
        else: return False

    def _try_lock(self, handle) -> None:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(self, handle) -> None:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def acquire(self, *, reclaim_stale: bool = False) -> None:
        del reclaim_stale  # OS leases make explicit stale reclamation unnecessary.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o666)
        handle = os.fdopen(descriptor, "r+b")
        try:
            # Windows byte-range locks need a byte to exist.  Writing padding
            # before acquiring is harmless because every contender writes the
            # same bytes and ownership is decided by the kernel lock.
            handle.seek(0, os.SEEK_END)
            if handle.tell() < self._PAYLOAD_SLOT:
                handle.write(b"\0" * (self._PAYLOAD_SLOT - handle.tell())); handle.flush()
            try:
                self._try_lock(handle)
            except OSError as exc:
                handle.close()
                raise LockContentionError(f"active shard lock: {self.path}") from exc
            payload = {"format": "mink_shard_lock", "version": 2, "pid": os.getpid(),
                       "host": socket.gethostname(), "mechanism": "os-file-lock"}
            encoded = canonical_json_bytes(payload)
            if len(encoded) > self._PAYLOAD_SLOT: raise StorageError("lock payload exceeds fixed slot")
            handle.seek(0); handle.write(encoded.ljust(self._PAYLOAD_SLOT, b" ")); handle.truncate(self._PAYLOAD_SLOT)
            fsync_handle(handle)
            self._handle = handle; self._owned = True
        except BaseException:
            if self._handle is None:
                try: handle.close()
                except Exception: pass
            raise

    def owner_payload(self) -> dict | None:
        try:
            if self._handle is not None:
                self._handle.seek(0); raw = self._handle.read(self._PAYLOAD_SLOT)
            else:
                raw = self.path.read_bytes()
            return json.loads(raw.decode("utf-8").strip().strip("\x00"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None

    def release(self) -> None:
        if not self._owned: return
        handle, self._handle = self._handle, None
        try:
            if handle is not None:
                try: self._unlock(handle)
                except OSError: pass
                handle.close()
        finally:
            self._owned = False

    def __enter__(self): self.acquire(); return self
    def __exit__(self, *_): self.release()
