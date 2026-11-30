# Dataset audit

## Status: BLOCKED for MINK

No MINK dataset, data manifest, license record, or token-count report was found. No MINK token count is available; no character/document count is presented as a token count.

## Separate historical candidate inspected

`D:\code\microcore_repo` is a distinct Git repository (`origin: https://github.com/infohub135908/microcore_files.git`, commit `d071f0b76bc33d75f58d423d530b968fec7417b6`). It contains a Microcore revision 7.3 pipeline, not a MINK reference. Search found no `mink` or `mink_files` reference in it.

- Nine `pipeline_output/*/filtered.jsonl` files exist: 1,030,140 bytes total and 74 newline records total.
- Bounded checks of `FineWeb-Edu/filtered.jsonl` (10 records) and `SWE-Gym/filtered.jsonl` (8 records) found no empty lines or malformed JSON before EOF; schemas differed as expected.
- FineWeb-Edu sample schema contains text/score/language/token-count metadata; SWE-Gym sample schema contains repository, patch, and test fields. No record contents are reproduced here.
- The Microcore pilot manifest advertises 100,000,000 planned tokens but lists zero shards and `NOT_READY`; this is metadata about a different project and **not an actual MINK token count**.

## Classification

| Resource | Classification | Reason |
|---|---|---|
| MINK training corpus | MISSING | Bounded MINK/data-location search found no corpus or manifest |
| Microcore JSONL samples | CONFIRMED_ASSET | Physical files and bounded schema checks verified |
| Microcore corpus as MINK data | REFERENCE_ONLY | No proven MINK ownership, license decision, tokenizer compatibility, or split policy |
| MINK data license/provenance registry | MISSING | No MINK-specific registry located |

Any future adoption must be an explicit data-governance decision with licensing, acquisition hashes, deduplication method, split design, and MINK-tokenizer counts—not an implicit reuse of these files.
