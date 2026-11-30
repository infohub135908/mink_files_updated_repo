# FORMAT COMPATIBILITY REPORT (v1 / v2 / v3)

## Current Format

Format v3 is the write format. It adds a fixed-width `index.off` random-access
index and removes the quadratic duplicate/resume scans of v2. The authoritative
document metadata remains `index.jsonl`; every new structure is derived.

## Version Summary

| Aspect | v1 | v2 | v3 |
|---|---|---|---|
| Layout | sibling files | directory | directory |
| Publication | individual writes | `os.replace(stage, published)` | same |
| Commit log | none | chained JSONL | chained JSONL + `index_off_bytes` |
| Random access | index scan | index scan; temporary offset index built by the reader | published `index.off`, one record + one JSONL line |
| Duplicate check | none | prior-index rescan | SQLite primary key while writing |
| Index validation | basic | duplicate rescan per record | one pass + disk-backed uniqueness catalog |
| Resume verification | caller count | per-document index rescan | sequential cursor + rolling source hash |
| Offsets | stored | derived or stored | derived or stored |
| Integrity | per-file hashes | manifest + SEAL | manifest + SEAL including `index.off` |

## Read Compatibility

| Reader \ Shard | v1 | v2 | v3 |
|---|---|---|---|
| `read_shard()` | ✅ `_legacy_read()` | ✅ `TokenShardReader` | ✅ `TokenShardReader` |
| `TokenShardReader` | ❌ (sibling layout) | ✅ | ✅ |
| Random access | via full iteration | temporary derived `index.off` | published `index.off` |

`TokenShardReader.verify()` accepts versions 2 and 3. Format v1 is handled only
by `_legacy_read()` through `read_shard()`.

## v2 Reader Behaviour

A v2 shard has no `index.off`. On the first `get_document()` call the reader
streams `index.jsonl` once, builds a temporary 32-byte-record index in the
system temp directory, fsyncs it, and uses it for subsequent lookups. The
published v2 directory is never modified. Reader stats expose
`offset_index_build_records`; `close()` removes the temporary directory.

This keeps v2 random access efficient without requiring a migration before
reading.

## v2 → v3 Migration

`migrate_shard_v2_to_v3(source_directory, shard_id, destination_directory,
tokenizer=...)`:

1. verifies the source v2 shard;
2. copies `ids.bin`, `index.jsonl`, `commits.jsonl`, and optional `offsets.bin`
   into a new staging directory;
3. streams `index.jsonl` once to build `index.off`;
4. writes a v3 `stage.json`, a single v3 commit record, a new manifest, and a
   new SEAL;
5. publishes to the destination and verifies it.

The source shard is not modified. The destination must not already exist.
`test_compatibility.py` compares every sampled document and all source hashes
before and after migration.

## Validation Rules (v3)

`TokenShardReader.verify()` requires:

1. `format == "mink_token_shard"`, `version in (2, 3)`, `completed == true`;
2. required manifest fields, including `files`;
3. required file hashes for the version and offset mode;
4. supported dtype, byte order, and offset mode;
5. v3 `index_off_bytes` is an integer;
6. tokenizer hash match when a tokenizer is supplied;
7. valid SEAL digest, manifest hash, and `seal.files == manifest.files`;
8. matching SHA-256 for every manifest file;
9. contiguous ordinals/token ranges/byte ranges;
10. `index.off` records agree with the JSONL rows;
11. unique document IDs and a matching source-prefix hash;
12. exact final file lengths.

A manifest that omits a required file hash is rejected before hashing; this is
covered by `test_manifest_missing_file_hash_is_rejected`.

## Corruption Tests

| Mutation | Expected result | Test |
|---|---|---|
| Truncated `index.off` | `CorruptShardError` | `test_v3_corrupt_offset_index_rejected` |
| Missing `index.off` in a published shard | `CorruptShardError` | `test_v3_corrupt_offset_index_rejected` |
| Corrupt offset record, re-sealed | `CorruptShardError` | `test_random_access.py` |
| Truncated JSONL index | error | `test_corrupt_jsonl_index_is_rejected` |
| Duplicate ID in published JSONL, re-sealed | error | `test_duplicate_id_in_published_index_is_rejected` |
| Missing file hash in manifest, re-sealed | `CorruptShardError` | `test_manifest_missing_file_hash_is_rejected` |
| Missing/truncated `index.off` during resume | rebuilt from JSONL | `test_missing_and_truncated_offset_index_are_rebuilt_on_resume` |
| Corrupt writer catalog | discarded and rebuilt | `test_corrupt_catalog_is_rebuilt` |
| Rebuilt `index.off` after publication | equivalent after re-seal | `test_rebuilt_offset_index_after_recovery` |

## Limits

* v1 is read-only; there is no v1 migration helper.
* Migration is a full copy, not an in-place rewrite.
* `index.off` is sealed after publication; rebuilding it requires recomputing
  the manifest and SEAL (the test helper does this explicitly).
* Compatibility is tested on this Windows host with synthetic shards and the
  preserved v1 fixture; it is not a claim about every historical writer.
