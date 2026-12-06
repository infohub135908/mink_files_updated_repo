# SCI-010 — Final Disposition

**Dataset:** MINK-SCI-010 — Greengenes 16S rRNA Database (modified for DeepTaxa)
**Source directory:** `D:\mink_mission_staging\raw\MINK-SCI-010\systems-genomics-lab__greengenes\`
**Decision date:** 2026-12-06
**Decision:** `EXCLUDE_UNSUPPORTED_BIOLOGICAL_SEQUENCE`
**Canonical candidate status:** `UNSUPPORTED_FORMAT`
**Supersedes:** the generic `PENDING_TOKENIZATION` placeholder used by the original finalizer.

This decision is final for Mission C. It does **not** ingest raw genomic sequence.
It does **not** modify any original file.

---

## 1. What the dataset actually contains

| File | Bytes | SHA-256 (prefix) |
|---|---:|---|
| `gg_2024_09_training.fna.gz` | 101,082,158 | `277d990a1e476c149ba2…` |
| `gg_2024_09_training.tsv.gz` | 2,756,664 | `266a90b974562e09f646…` |
| `gg_2024_09_testing.fna.gz` | 25,272,074 | `d79347cb231edc72371c…` |
| `gg_2024_09_testing.tsv.gz` | 828,270 | `d5268e7980ce81a39a52…` |
| `README.md` | 6,056 | `03b43fe72534895b1743…` |
| `.gitattributes` | 2,506 | `81544c05b085b6c799bd…` |

Full hashes: `audit/sci_010_source_hashes.json`.

The dataset is 346,671 records of 16S rRNA nucleotide sequence (277,336 training +
69,335 testing) plus a taxonomy table with eight columns:
`sequence_id, domain, phylum, class, order, family, genus, species`.

Inspection confirms:

- the `.fna.gz` payload is raw nucleotide sequence (FASTA headers + ACGT lines);
- the `.tsv.gz` payload is a taxonomy label per sequence ID;
- there is no explanatory prose, no algorithm, no code, and no computational
  reasoning content.

## 2. Why it was never ingested

The recovery pipeline recognises text/code formats. It has no FASTA/taxonomy
reader, so SCI-010 produced `raw_rows = 0` and zero clean records. It is the only
one of the 42 recovered datasets with an empty promoted output.

This is a format mismatch, not a corruption: all four payload files are present,
gzip-valid, and hash-recorded.

## 3. Option evaluation

| Option | Result |
|---|---|
| Ingest raw nucleotide sequence | **Rejected.** Raw ACGT sequence is not computational/technical language content and would distort the corpus distribution. The mission explicitly forbids ingesting raw genomic sequence merely to make the dataset non-empty. |
| Build a dedicated FASTA/taxonomy parser | **Not justified.** It would add a new parser, new tests, and a new failure surface for one small dataset whose computational value to a technical LM is negligible. The taxonomy table adds only short label strings. |
| Extract only taxonomy labels | **Rejected.** 346k short label rows are not a meaningful technical corpus and would be dominated by repeated taxonomic ranks. |
| Exclude | **Selected.** Zero rows, zero bytes contributed, no parser risk, and a precise, documented reason. |

## 4. Licensing and provenance note

The dataset card declares `license: bsd-3-clause`. That is a data-card claim, not
an independently re-verified upstream grant, and the underlying Greengenes
provenance carries its own terms. Because the dataset is excluded on format and
value grounds, no license conflict needs to be resolved for training. The
license evidence remains recorded in `LICENSING_EVIDENCE_MATRIX.csv`
(`LICENSE_EVIDENCE_ACCEPTABLE_BUT_FORMAT_UNSUPPORTED`).

## 5. Authoritative status alignment

| Artifact | Status used |
|---|---|
| `phase_f_dataset_dispositions.json` | `NOT_INGESTED_UNSUPPORTED_FORMAT` |
| `CANDIDATE_DISPOSITION_RECONCILIATION.csv` | `UNSUPPORTED_FORMAT` / `GENOMIC_FASTA_TSV_NOT_READABLE` |
| `FINAL_CORPUS_MANIFEST.json` | `EXCLUDED_UNSUPPORTED_BIOLOGICAL_SEQUENCE` |
| `FINAL_CORPUS_README.md` | `EXCLUDED_UNSUPPORTED_BIOLOGICAL_SEQUENCE` |
| Original finalizer label | `PENDING_TOKENIZATION` — **superseded and not carried forward** |

## 6. Consequence

- Records contributed to the final training corpus: **0**.
- UTF-8 bytes contributed: **0**.
- Tokenizer-training records contributed: **0**.
- MINK tokens contributed: **0** (not measured; correctly zero because excluded).

No parser is built. No original file is modified.
