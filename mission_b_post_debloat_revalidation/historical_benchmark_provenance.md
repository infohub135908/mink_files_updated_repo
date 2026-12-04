# Mission B — Historical Benchmark Provenance

**Report created:** 2026-12-04 15:05 +04:00
**Scope:** reconstruction of the Mission B performance measurements and their relationship to the Windows debloating pass.

---

## 1. Repository state at investigation time

| Field | Value |
|---|---|
| Branch | `main` |
| HEAD | `08cdc8cf8cac2abfa5057f8a59a142bfd5572cbc` |
| HEAD commit time | 2026-12-01 05:41:37 +04:00 |
| Working tree | 106 status entries: 14 modified, 13 untracked, 79 staged `__pycache__`/`.pyc` deletions |
| Benchmark script | `tokenizer/tools/benchmark_bpe_training.py` — unchanged since commit `7691894` (2026-12-01 03:48:49) |
| Trainer code vs HEAD | `training.py` +173/−22 lines, `bpe_train_packed.py` +55/−22 lines (uncommitted closure work); `bpe_train_fast.py` unchanged |
| Historical CSVs | Present, untracked/modified per repository state; not modified by this investigation |

### Does the current tree match the code that produced the historical CSVs?

Not byte-for-byte. All historical CSVs were written **before** HEAD (`08cdc8c`, 05:41) and before the uncommitted closure changes to `training.py` and `bpe_train_packed.py`:

- The uncommitted `training.py` diff adds checkpoint v2 (semantic digest, atomic publish, `load_checkpoint` validation, `checkpoint_from_run`), bounded `DirectoryCorpus` reads, and four short "no resume for this trainer" guards inside `train_byte_bpe`. The `SyntheticCorpus` + timing path appears unchanged.
- The uncommitted `bpe_train_packed.py` diff touches construction/validation (scale, weights), `_flat`/`_unflat` helpers, and merge-prefix replay in `train()`. The diff hunks do not cover the pair-selection/merge loop (`_best`, `_merge_pair`, `_initialize`).
- `bpe_train_fast.py` is unchanged in the working tree; its last commit is `68832b2` (2026-12-01 05:40:29).

**Consequence:** the hot paths are believed unchanged, but this is an inspection-based assessment, not a benchmark result. Any rerun must confirm hash equality to prove the same work was done.

---

## 2. Historical artifacts

All timestamps are file modification times on this machine (2026-12-01, +04:00).

| CSV | mtime | Rows | Configurations | Repeats |
|---|---|---:|---|---:|
| `tokenizer/benchmarks/mission_b/BPE_TRAINING_SCALABILITY.csv` | 03:39:24 | 6 | incremental, compact, weighted @ 1 & 4 MiB | 1 |
| `tokenizer/benchmarks/mission_b/BPE_SCALE_8MB.csv` | 03:43:57 | 1 | incremental @ 8 MiB | 1 |
| `tokenizer/benchmarks/mission_b/BPE_PACKED_COMPARE.csv` | 04:37:20 | 4 | incremental + packed @ 1 & 4 MiB | 1 |
| `tokenizer/benchmarks/mission_b/BPE_PACKED_8MB.csv` | 04:48:51 | 1 | packed @ 8 MiB | 1 |
| `tokenizer/benchmarks/mission_b/BPE_PACKED_16MB.csv` | 05:03:27 | 1 | packed @ 16 MiB | 1 |
| `tokenizer/benchmarks/mission_b/BPE_PACKED_32MB.csv` | 05:32:41 | 1 | packed @ 32 MiB | 1 |

`BPE_TRAINING_SMOKE.csv` (03:02:14) is a 64 KiB smoke run and is not part of the reported scaling table.

### Values used in the historical Mission B table

| Corpus | Implementation | `seconds` | Peak `peak_wset` (bytes) | Peak (MiB) | Source CSV |
|---:|---|---:|---:|---:|---|
| 1 MiB | incremental | 20.7603 | 1,144,397,824 | 1091.4 | `BPE_PACKED_COMPARE.csv` |
| 1 MiB | packed | 54.1495 | 126,111,744 | 120.3 | `BPE_PACKED_COMPARE.csv` |
| 4 MiB | incremental | 105.0556 | 4,284,727,296 | 4086.2 | `BPE_PACKED_COMPARE.csv` |
| 4 MiB | packed | 222.3576 | 359,944,192 | 343.3 | `BPE_PACKED_COMPARE.csv` |
| 8 MiB | incremental | 253.7613 | 4,531,630,080 | 4321.7 | `BPE_SCALE_8MB.csv` |
| 8 MiB | packed | 434.0332 | 671,674,368 | 640.6 | `BPE_PACKED_8MB.csv` |
| 16 MiB | packed | 870.9549 | 1,295,093,760 | 1235.1 | `BPE_PACKED_16MB.csv` |
| 32 MiB | packed | 1747.6468 | 2,461,679,616 | 2347.6 | `BPE_PACKED_32MB.csv` |

Historical packed/incremental time ratios (recalculated from the CSVs): **2.608×** (1 MiB), **2.117×** (4 MiB), **1.710×** (8 MiB).

---

## 3. Reconstructed methodology

Source: `tokenizer/tools/benchmark_bpe_training.py` (113 lines, unchanged).

| Question | Answer | Evidence |
|---|---|---|
| Which script? | `tokenizer/tools/benchmark_bpe_training.py` | file; reports cite it |
| Fresh process per run? | **Yes.** `spawn()` launches `python benchmark_bpe_training.py --worker …` via `subprocess.run` for each repeat | lines 45–65, 92–100 |
| Timing method | `TrainingRun.seconds` from `time.perf_counter()` around the trainer call | `training.py` lines 297, 320 |
| What is inside the timed region? | Synthetic **corpus generation + streaming + fingerprint hashing + training**. Interpreter startup and imports are outside it | `training.py` lines 296–320; `SyntheticCorpus.__iter__` yields documents lazily |
| What is outside? | Worker startup, imports, sample encode, memory probe | `benchmark_bpe_training.py` lines 28–34, 57–59 |
| Peak memory method | `peak_process_bytes()` → `psutil` `peak_wset` on Windows, read in the worker **after** training | `benchmark_bpe_training.py` line 34; `benchmark_storage_scalability.py::peak_rss_bytes` |
| Warm-up? | **None.** Fresh process, no warm-up loop | script |
| Explicit GC? | **None** | script |
| Dataset preparation | Synthetic, in-memory, generated inside the timed region; no disk corpus, no external download | `SyntheticCorpus` |
| Determinism guard | Script aborts if tokenizer/corpus hashes differ across repeats of a job | lines 101–104 |
| Actual repeats | **1** in every historical row (`repeat=1`, one row per configuration) | CSV columns |

### Corpus/config mapping

`documents = ceil(total_bytes / 8192)`; `document_bytes = 8192`; `vocab_size = 512`.

| target_mib | documents | source_bytes |
|---:|---:|---:|
| 1 | 128 | 1,048,576 |
| 4 | 512 | 4,194,304 |
| 8 | 1,024 | 8,388,608 |
| 16 | 2,048 | 16,777,216 |
| 32 | 4,096 | 33,554,432 |

---

## 4. Commands: documented vs inferred

| Artifact | Command evidence | Status |
|---|---|---|
| `BPE_PACKED_COMPARE.csv` | `MISSION_B1_ARCHITECTURE_COMPARISON.md` lines 18–19: `tools/benchmark_bpe_training.py --sizes-mib 1,4 --vocab-size 512 --doc-bytes 8192 --repeats 1 --implementations incremental,packed` | **Documented** |
| `BPE_TRAINING_SCALABILITY.csv` | `BENCHMARK_METHODOLOGY.md` line 40 shows `--sizes-mib 1,4 --vocab-size 512 --repeats 2`, but the CSV contains only `repeat=1` rows and includes `incremental,compact,weighted`. The actual command is not recorded verbatim | **Partially documented / inferred** |
| `BPE_SCALE_8MB.csv` (incremental 8 MiB) | No command text in any report. Inferred: `--sizes-mib 8 --vocab-size 512 --doc-bytes 8192 --repeats 1 --implementations incremental` | **Inferred** |
| `BPE_PACKED_8MB.csv` | Inferred: `--sizes-mib 8 … --repeats 1 --implementations packed` | **Inferred** |
| `BPE_PACKED_16MB.csv` | Inferred: `--sizes-mib 16 … --implementations packed` | **Inferred** |
| `BPE_PACKED_32MB.csv` | Inferred: `--sizes-mib 32 … --implementations packed` | **Inferred** |
| Seed | Not stored in the CSV; script default is `20261201` | **Unknown whether overridden** |

The seed is not recorded per row, and the 8/16/32 MiB invocations are not preserved verbatim. They are reconstructible only by assuming defaults and the values recorded in the CSV columns.

---

## 5. Reproducibility and internal consistency

- Each CSV stores `tokenizer_sha256`, `corpus_fingerprint`, `sample_ids_sha256`, so the *training result* is auditable and should reproduce byte-for-byte.
- The same configuration has matching hashes across files (e.g., incremental 1 MiB = `70cdfa92…` in both `BPE_TRAINING_SCALABILITY.csv` and `BPE_PACKED_COMPARE.csv`; incremental 4 MiB = `1c2ec9f9…` in both).
- **However, the timings for the same configuration disagree materially:**

| Config | `BPE_TRAINING_SCALABILITY.csv` | `BPE_PACKED_COMPARE.csv` | Difference |
|---|---:|---:|---:|
| incremental, 1 MiB | 11.5415 s / 687.8 MiB | 20.7603 s / 1091.4 MiB | 1.80× time, 1.59× memory |
| incremental, 4 MiB | 73.9028 s / 2444.2 MiB | 105.0556 s / 4086.2 MiB | 1.42× time, 1.67× memory |

Identical tokenizer and corpus hashes, different time/memory. The likely explanation is that the incremental trainer changed between the two runs (the `_remove_edge` re-offer fix is committed in `68832b2`, 05:40, after the 03:39 CSV; the 04:37 run may already have used the fix in the working tree), and/or host load differed. This cannot be resolved from the artifacts alone.

**Conclusion:** the historical measurements are valid historical observations, but they are **single-run and demonstrably sensitive** to code version/system conditions. They must not be treated as a stable baseline.

---

## 6. Debloating-overlap classification

### Timeline

| Time (2026-12-04, +04:00) | Activity |
|---|---|
| 12:42:16 | boot (Kernel-General event 12 at 12:42:17) |
| 13:04:24–13:04:26 | Gaming Services service → disabled |
| 13:04 / 14:45 | Windows Update downloads (11 updates found at 12:59) |
| 14:19:21 | SysMain → disabled |
| 14:21:18 | Geolocation, Offline Files, WER → disabled; Storage, Downloaded Maps → demand |
| 14:30–14:54 | repeated Appx `0x5` cleanup failures for GamingServices |
| 14:43–15:00:49 | Visual Studio installer background download (final Success) |
| 15:00:32 | latest Appx operational event observed |

### Classification table

| Historical run | Timestamp | Debloating overlap | Basis |
|---|---|---|---|
| `BPE_TRAINING_SCALABILITY.csv` | 2026-12-01 03:39:24 | **Confirmed no overlap** | debloat evidence begins 2026-12-04 13:04; machine was shut down 12/1 05:55 → 12/4 12:42 |
| `BPE_SCALE_8MB.csv` | 2026-12-01 03:43:57 | **Confirmed no overlap** | same |
| `BPE_PACKED_COMPARE.csv` | 2026-12-01 04:37:20 | **Confirmed no overlap** | same |
| `BPE_PACKED_8MB.csv` | 2026-12-01 04:48:51 | **Confirmed no overlap** (see caveat) | same; a BITS start-type toggle at 04:48:32 is adjacent, but no download job is logged |
| `BPE_PACKED_16MB.csv` | 2026-12-01 05:03:27 | **Confirmed no overlap** | same |
| `BPE_PACKED_32MB.csv` | 2026-12-01 05:32:41 | **Confirmed no overlap** | same |

**Distinguishing the three influence types for the historical runs:**

- *Tool actively consuming CPU/memory/disk during a run:* no evidence on 12/1. The only 12/1 system-log service events are four BITS start-type toggles (02:17, 02:21, 04:48, 04:50); BITS client/WU logs contain no jobs on 12/1, so interference is unconfirmed.
- *Tool changing configuration before a run:* the debloat-specific changes (SysMain, Geolocation, Offline Files, WER, Gaming Services) are all 2026-12-04, i.e. three days **after** the benchmarks and after a three-day shutdown. No such change preceded the 12/1 runs.
- *Completed debloating no longer running:* not applicable to the 12/1 runs. It describes the current machine, where the debloat pass is recent and cleanup is still finishing.

### Non-timing artifacts on 2026-12-04

For completeness: the closure artifacts (`differential_audit.json` 13:02, `REAL_QUALITY_RESULTS.*` 13:45, `pytest-full-final.log` 13:51) and the earlier audit's differential rerun (14:29) ran **during** the Windows Update/debloat window. They are correctness/quality artifacts, not performance timings, and no timing claim depends on them. They are noted only to keep the timeline honest.

---

## 7. Missing or uncertain evidence

1. Exact CLI invocations and seed for the 8, 16 and 32 MiB runs are not recorded; only CSV columns survive.
2. No per-run start/end timestamps exist; file mtimes are the only temporal anchor.
3. No CPU, memory-pressure, paging, or concurrent-activity logs were captured during the historical runs.
4. Historical runs are single-run (`repeat=1`); no variance estimate exists.
5. Two historical artifacts disagree on the same configuration (section 5), and the cause cannot be proven from the artifacts.
6. PowerShell history (`ConsoleHost_history.txt`, last written 14:20:28 on 12/4) contains no benchmark or debloat commands, so it does not document either activity.
