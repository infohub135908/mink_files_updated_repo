# MINK token shard format v1

A completed shard consists of `<id>.ids`, optional `<id>.offsets`, `<id>.index.jsonl`, and `<id>.manifest.json`. A partial shard uses `.partial.*` names and must not be consumed.

`ids` is contiguous fixed-width little-endian unsigned token IDs. The manifest declares `token_dtype`: `uint16_le` only when maximum tokenizer ID is at most 65,535; otherwise `uint32_le` through 4,294,967,295. No silently narrowing conversion is allowed. `offsets` stores a pair of little-endian uint64 byte positions `(start, end)` for every token.

The manifest contains format name/version, completion status, shard ID, tokenizer hash, vocabulary size, max ID, dtype, byte order, special IDs, offset policy, document/token/source-byte totals, byte lengths, and SHA-256 checksums for every final payload. Each JSONL index row includes ordinal, source/document IDs, source SHA-256, source byte count, token start/count, and precise ID/offset byte ranges.

Writer order is data fsync, offsets fsync, index fsync, checkpoint-manifest atomic replace. Completion atomically renames data/index files then publishes the final manifest. Resume verifies tokenizer hash, dtype, offset policy, and file lengths before accepting the contiguous prefix.
