# CRASH RECOVERY AND DURABILITY (FORMAT v3)

## Recovery Model

A shard is written into `{shard_id}.stage/`. Data files are appended and
fsynced, then a chained commit record is appended and fsynced, then the
in-memory committed state advances. Recovery truncates everything after the
last valid commit and rebuilds derived structures. A sealed stage is published
with one `os.replace()` directory rename.

The guarantees below are process-crash guarantees. Power-loss durability is
not claimed; see the final section.

## Commit Protocol

For each group commit:

1. Append IDs, optional offsets, the JSONL index row, and the 32-byte
   `index.off` record to their files.
2. Flush/fsync `ids.bin`, `index.jsonl`, `index.off`, and optional
   `offsets.bin`.
3. Append a commit record to `commits.jsonl`; fsync it.
4. Advance the in-memory committed state.
5. Commit the SQLite uniqueness catalog.

A process crash before step 3 leaves uncommitted bytes; recovery truncates to
the previous commit. A crash after step 3 preserves the commit; the catalog is
discarded and rebuilt from the committed index on resume.

## Failpoints Exercised

Writer failpoints exit with `os._exit(86)`:

```
before_ids, partial_ids, after_ids, after_ids_flush,
partial_offsets, after_offsets,
before_index, partial_index, during_index, after_index, after_index_off,
before_data_sync, after_data_sync,
before_commit_append, partial_commit, during_commit, after_commit,
during_manifest, partial_manifest, after_manifest,
during_seal, partial_seal, after_seal,
before_publish, after_publish
```

Recovery failpoints exit with `os._exit(87)`:

```
recovery_before_truncate, recovery_after_truncate,
recovery_before_publish, recovery_after_publish
```

Resume failpoints:

```
resume_after_verify, resume_before_write
```

`test_recovery_failpoints.py` runs 25 writer, 4 recovery, and 2 resume
failpoints. The older `test_crash_recovery.py` script remains available but is
not collected by pytest because its internal function takes explicit
arguments.

## Observed Recovery Results

| Boundary | Committed documents after recovery |
|---|---|
| Before/inside ID, offset, JSONL, offset-index, or commit append | 0 |
| After commit fsync | 5 of 5 |
| During/after manifest or SEAL write | 5 of 5, recovered to stage |
| After SEAL, before publication | 5 of 5, recovered to stage |
| After publication | 5 of 5, published and verified |

The exact per-failpoint results are printed by
`python tokenizer\tests\test_recovery_failpoints.py`.

## Recovery Algorithm

```python
def recover_shard(directory, shard_id, reclaim_stale_lock=False, tokenizer=None):
    lock = ShardLock(directory / f".{shard_id}.lock")
    lock.acquire(reclaim_stale=reclaim_stale_lock)
    try:
        published = directory / shard_id
        stage = directory / f"{shard_id}.stage"
        if published.exists():
            TokenShardReader(directory, shard_id, tokenizer).verify()
            return published
        if not stage.is_dir():
            raise IncompleteShardError(...)
        if (stage / "SEAL").exists():
            temporary = directory / f"recovercheck_{shard_id}"
            stage.replace(temporary)
            try:
                TokenShardReader(directory, temporary.name, tokenizer).verify()
            finally:
                temporary.replace(stage)
            os.replace(stage, published)
            TokenShardReader(directory, shard_id, tokenizer).verify()
            return published
        config = _small_json(stage / "stage.json")
        _load_commits(stage, config, repair_tail=True)
        return stage
    finally:
        lock.release()
```

`_load_commits()` streams the commit chain, stops at the first invalid/torn
record, truncates the commit log and data files to the last valid lengths,
rebuilds a missing or short `index.off` from the committed JSONL prefix, and
runs a single-pass index validation with a disk-backed uniqueness catalog.

## Publication

`TokenShardWriter.close()` performs a final commit, deletes the catalog,
validates the index, hashes every published file, writes `manifest.json` and
`SEAL` atomically, renames the stage directory, and verifies the published
shard. `index.off` is included in the manifest and seal.

## Locking

`ShardLock` uses `msvcrt.locking` on Windows and `fcntl.flock` on POSIX. The
kernel releases the lease when the owning process exits, including
`os._exit()` and `kill -9`. The lock-file payload (PID, host) is diagnostic
only. `reclaim_stale` is accepted for compatibility but does not decide
ownership.

Tests exercise:

* two writers on one shard (`LockContentionError` for the second);
* six contenders against one holder;
* a crashed writer followed by a successful lock probe and resume;
* two concurrent recovery processes, where one may report contention and the
  other completes;
* stale PID payloads that must not block a new writer;
* independent writers on different shards;
* readers concurrent with an active writer;
* a second writer rejected while a reader holds a published shard.

## Durability Boundary

### Process termination

All file descriptors are closed by the kernel and the OS lock is released.
Recovery works from the last valid commit. This is tested.

### OS crash / power loss

The implementation fsyncs file contents before the commit record, but does not
fsync the containing directory after file creation or after `os.replace()`.
A power loss may therefore lose a newly created directory entry or a rename
even when the file data reached the disk. No power-loss durability guarantee is
made.

### Committed ID bytes

The commit record covers counters and the source-prefix hash, not a
per-document hash of the committed ID bytes. Resume verifies the source prefix
and the JSONL index, but a same-length bit flip inside an already-committed
`ids.bin` region is not detected by resume alone. The published manifest/SEAL
detects it at verification time. This is a deliberate scope limit of the
prototype, not a claim of full crash-consistency for arbitrary media
corruption.

### Publication atomicity

`os.replace()` of a directory is atomic on the tested Windows/NTFS volume for
process crashes. Power-loss atomicity of directory metadata is not proven.

## Concurrency Model

* Writers: one per shard, enforced by the OS lock.
* Readers: only the published directory; the stage directory is not a shard.
* Published shards are immutable; a second writer is rejected even while
  readers are active.
* Multiple readers need no locks.

## Limits

1. Power-loss durability and directory fsync are not implemented or claimed.
2. No per-document checksum of committed ID bytes is stored in the commit log.
3. Recovery/validation is single-machine; no distributed consensus.
4. The 512 MiB stress run is a single synthetic workload on this host, not a
   universal filesystem claim.
