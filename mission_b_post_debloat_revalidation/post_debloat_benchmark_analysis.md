# Mission B — Post-Debloat Benchmark Analysis

**Report created:** 2026-12-04 15:05 +04:00
**Status:** **No new benchmark runs were performed.** This is a deliberate stop, not a failure to execute.

---

## 1. Why there are no post-debloat measurements

Two independent gates failed before Phase 3:

1. **Restart gate (Phase 1.4).** Windows booted at 2026-12-04 12:42:16 +04:00. The debloat-specific changes occurred **after** that boot — Gaming Services disabled 13:04, SysMain disabled 14:19, Geolocation/Offline Files/WER disabled 14:21 — and a Component-Based Servicing reboot is still pending (`RebootPending = True`). The machine has **not** been restarted since debloating. The mission requires stopping before benchmarking in exactly this case.
2. **Stability gate (Phase 2).** Even setting the reboot aside, the environment was not settled: Windows Update had found 11 updates and was downloading them, the Visual Studio installer was downloading in the background until 15:00:49, Appx cleanup events continued through 15:00:32, and free physical memory was only 172–388 MB with Opera, Roblox, Discord and Teams running (297 processes).

Running the benchmark under those conditions would have produced numbers dominated by contention and paging, and would have violated the mission rules.

**Sample size for post-debloat measurements: 0.** `post_debloat_benchmark_results.csv` therefore contains only its header row.

---

## 2. Historical reference values (retained, not superseded)

These are the historical observations from 2026-12-01, reproduced here for the eventual comparison. They are single-run (`repeat=1`) and are **not** statistically stable.

| Corpus | Implementation | Time (s) | Peak WS (MiB) | Packed/incremental ratio |
|---:|---|---:|---:|---:|
| 1 MiB | incremental | 20.7603 | 1091.4 | — |
| 1 MiB | packed | 54.1495 | 120.3 | 2.608× |
| 4 MiB | incremental | 105.0556 | 4086.2 | — |
| 4 MiB | packed | 222.3576 | 343.3 | 2.117× |
| 8 MiB | incremental | 253.7613 | 4321.7 | — |
| 8 MiB | packed | 434.0332 | 640.6 | 1.710× |
| 16 MiB | packed | 870.9549 | 1235.1 | — |
| 32 MiB | packed | 1747.6468 | 2347.6 | — |

---

## 3. Old-versus-new comparison

**Not possible.** There are no new measurements to compare. No claim about post-debloat speed or memory is made in this report. In particular:

- No statement that debloating improved or degraded performance is supported.
- No historical value is marked invalid; the historical runs are classified **confirmed no overlap** with debloating (see `historical_benchmark_provenance.md` §6).
- No historical value is replaced.

---

## 4. Historical measurement quality (what the evidence shows)

1. **Single-run.** Every historical row has `repeat=1`. No variance, confidence interval, or warm-up replicate exists.
2. **Internal contradiction for the same configuration.** Incremental 1 MiB appears as 11.5415 s / 687.8 MiB in `BPE_TRAINING_SCALABILITY.csv` and as 20.7603 s / 1091.4 MiB in `BPE_PACKED_COMPARE.csv`, with identical tokenizer and corpus hashes. Incremental 4 MiB shows the same pattern (73.9028 s vs 105.0556 s). Something changed between the runs — most plausibly the incremental trainer's heap re-offer fix (committed later) and/or host load. This proves the historical timings are sensitive to conditions that were not controlled or recorded.
3. **Possible adjacent servicing activity.** On 2026-12-01, four BITS start-type toggles were logged (02:17, 02:21, **04:48**, 04:50). The `BPE_PACKED_8MB.csv` file was written at 04:48:51, nineteen seconds after the 04:48:32 toggle. No BITS transfer job is logged, so interference is **unconfirmed**, but the 8 MiB packed number deserves lower confidence than the others.
4. **Memory measurements on an 8 GB host.** `peak_wset` is resident working set. On a machine with limited RAM, Windows can trim/paging-limit a process, so the recorded peak may understate the true algorithmic footprint — especially the 4 MiB and 8 MiB incremental runs (4,086 and 4,322 MiB peak on a 7,937 MB machine).

---

## 5. Phase 4 questions, answered from available evidence

| Question | Answer |
|---|---|
| 1. Are post-debloat measurements more consistent? | **Unknown** — no post-debloat measurements exist. |
| 2. Do historical measurements appear affected by system activity? | **Possibly, unconfirmed.** The 8 MiB packed run is adjacent to a BITS toggle; the same-config discrepancy shows uncontrolled factors. |
| 3. Do new timings differ materially? | **Unknown** — no new timings. |
| 4. Did memory measurements change? | **Unknown** — no new measurements. |
| 5. Could differences be explained by environment, variation, I/O, or pressure? | Cannot be assessed without new data. The known candidates are run-to-run variation (single runs), code-version drift, Windows Update/installer activity, and memory pressure on an 8 GB host. |
| 6. Is the evidence sufficient to replace historical claims? | **No.** Historical values remain historical records; none are replaced or newly endorsed as current. |

---

## 6. Resource envelope for a safe future run (planning only)

Historical peaks versus this machine's 7,937 MB visible RAM (currently ~300 MB free, with the OS and startup apps consuming the rest):

| Configuration | Historical peak | Practical free-RAM floor before launch* | Feasibility on this host |
|---|---:|---:|---|
| packed 1 MiB | 120.3 MiB | ~2.2 GB | Feasible |
| packed 4 MiB | 343.3 MiB | ~2.4 GB | Feasible |
| packed 8 MiB | 640.6 MiB | ~2.7 GB | Feasible after closing apps |
| packed 16 MiB | 1235.1 MiB | ~3.3 GB | Feasible after closing apps |
| packed 32 MiB | 2347.6 MiB | ~4.4 GB | Feasible only with apps closed and no servicing |
| incremental 1 MiB | 1091.4 MiB | ~3.1 GB | Feasible after closing apps |
| incremental 4 MiB | 4086.2 MiB | ~6.1 GB | Tight; close everything, monitor paging |
| incremental 8 MiB | 4321.7 MiB | ~6.4 GB | **High risk** on 8 GB; run only if free RAM is sufficient and no paging is observed, otherwise skip |

\* Heuristic: historical peak + ~2 GB OS/headroom. Not a guarantee; check commit charge and page-file activity before and during each run.

Additional constraints for the eventual run:

- The benchmark corpora are generated in memory (`SyntheticCorpus`), so disk type/location does not affect corpus I/O. The page file on the C: SSD will absorb overflow, which can distort timing — another reason to keep memory headroom.
- Run configurations **sequentially**, never concurrently; confirm the previous worker exited before the next launch.
- Do not run while Windows Update, the VS installer, Appx cleanup, or a search index pass is active.
- Keep the power plan and services as they are; do not tune the machine to improve results.

---

## 7. Planned methodology once the environment passes (for the next attempt)

1. After a manual restart and a settled system, repeat Phase 2 sampling (CPU and available memory over an idle interval; confirm no servicing).
2. Run each safe configuration **three times**, each in a fresh subprocess, via the unchanged `tokenizer/tools/benchmark_bpe_training.py` with the reconstructed historical arguments (`--vocab-size 512 --doc-bytes 8192 --repeats 1`, one job per invocation, or `--repeats 3` if the same script is used; either way each repeat is a fresh worker).
3. Record available RAM before/after each run, peak `peak_wset`, `seconds`, `process_wall_seconds`, hashes, exit status, and a sampled CPU utilisation.
4. Verify `tokenizer_sha256` / `corpus_fingerprint` against the historical values before accepting any timing row.
5. Stop immediately on paging, memory pressure, non-deterministic hashes, or a worker failure.
6. If a configuration is unsafe, record it as skipped with the reason — do not substitute a different corpus or implementation.

---

## 8. Methodological caveats for the future comparison

- Historical `seconds` includes synthetic corpus generation and fingerprint hashing inside the timed region; the same script must be used to keep the comparison like-for-like.
- `peak_wset` is OS-maintained and environment-sensitive; compare values on the same host, not across machines.
- The current working tree includes uncommitted checkpoint/DirectoryCorpus/packed-validation changes; hot paths are believed unchanged, but hash equality on the rerun is the required proof.
- Even a clean rerun will not *prove* that debloating caused any difference. It can only show whether current timings differ from the historical ones under the current conditions.
