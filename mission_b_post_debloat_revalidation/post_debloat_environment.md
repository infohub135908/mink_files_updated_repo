# Mission B — Post-Debloat Environment Report

**Report created:** 2026-12-04 15:05 +04:00
**Investigation window:** 2026-12-04 14:58 – 15:05 +04:00
**Mode:** read-only inspection (no settings, services, power plans, or files changed)
**Repository:** `D:\code\mink` (branch `main`, HEAD `08cdc8cf8cac2abfa5057f8a59a142bfd5572cbc`)

---

## 1. System information

| Field | Value |
|---|---|
| OS caption (CIM) | Microsoft Windows 11 Pro |
| Display version | 25H2 |
| Build | 26200.9974 (version 10.0.26200) |
| CPU | Intel(R) Core(TM) i7-10700 CPU @ 2.90 GHz |
| Cores / logical processors | 8 / 16 |
| Physical RAM (installed) | 8 GB DDR4 |
| RAM visible to OS | 7,937 MB |
| Disk C: | SSD (CT500MX500SSD1), 464.8 GB, 217.7 GB free |
| Disk D: | HDD (ST1000DM010-2EP102), 931.5 GB, 860.7 GB free |
| Repository location | `D:\code\mink` (on the HDD) |
| GPU | Intel(R) UHD Graphics 630 (not used by these CPU benchmarks) |
| Python | 3.14.6 at `C:\Python314\python.exe` |
| Active power plan | Ultimate Performance (`d4dbba6d-9235-475f-82fc-9680f8aeda2f`) |
| Page file | `C:\pagefile.sys`, 15,360 MB allocated, 820 MB in use at sample time |

> Note: the registry `ProductName` string still reads "Windows 10 Pro" (a known Windows 11 compatibility quirk); the CIM caption and build 26200 identify Windows 11 25H2.

---

## 2. Reboot verification (gate for Phase 3)

| Event | Timestamp (2026-12-04, +04:00) | Source |
|---|---|---|
| Operating system started | **12:42:17** | System log, Kernel-General event 12 |
| Event log service started | 12:42:42 | System log event 6005 |
| First post-boot service change | 12:43:35 | System log event 7040 |
| Gaming Services service → disabled | **13:04:24–13:04:26** | event 7040 |
| SysMain service → disabled | **14:19:21** | event 7040 |
| Geolocation / Offline Files → disabled; WER → disabled; Storage → demand; Downloaded Maps → demand | **14:21:18** | event 7040 |
| Appx package removal/cleanup events (latest observed) | **15:00:32** | `Microsoft-Windows-AppXDeploymentServer/Operational` |
| Investigation snapshot | 15:04:14 | this report |

**Uptime at snapshot: 2 h 21 m 58 s.**
**Last boot: 2026-12-04 12:42:16 +04:00.**
**No reboot has occurred since the debloating changes above.**

Corroborating pending-reboot state:

- `HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Component Based Servicing\RebootPending` = **True**
- `HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\WindowsUpdate\Auto Update\RebootRequired` = False
- `HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\PendingFileRenameOperations` = absent

**Gate result: FAILED.** Per the mission rules (Phase 1.4), performance benchmarking was stopped. A manual Windows restart is required before a clean post-debloating baseline can be established.

### Debloat-vs-boot timeline

```
2026-12-01 05:55  previous shutdown (before the benchmark week)
2026-12-04 12:42  boot (only boot of the day)
2026-12-04 12:43  service changes begin (BITS / IsolationSession toggling)
2026-12-04 13:04  Gaming Services disabled
2026-12-04 14:19  SysMain disabled
2026-12-04 14:21  Geolocation / Offline Files / WER disabled; Storage / Maps to demand
2026-12-04 14:48  last event-7040 change
2026-12-04 15:00  last Appx cleanup event (still active during this investigation)
```

---

## 3. Debloating evidence observed (read-only)

The following system state is consistent with a debloat pass applied **after** the 12:42 boot:

| Evidence | Detail |
|---|---|
| Services disabled | `SysMain` (Disabled), `DiagTrack` (Disabled), `Spooler` (Disabled), `WerSvc` (Disabled), `lfsvc` Geolocation (Disabled), Offline Files (Disabled) |
| Services changed to manual/demand | Storage Service, Downloaded Maps Manager, Windows Modules Installer (toggled), BITS (toggled) |
| Service inventory | 26 services Disabled, 195 Manual, 88 Automatic |
| Appx activity | 1,000 events in the operational log span 11/29 13:26 → 12/04 15:00:32; **200+ events are on 12/04** |
| Remaining Appx cleanup | Repeated `0x5` delete failures for `Microsoft.GamingServices_*` under `C:\Program Files\WindowsApps\Deleted\` at 14:30, 14:36, 14:42, 14:48, 14:54 |
| Windows Update (concurrent) | 12:59 "found 11 updates"; downloads at 13:04 and 14:45; `TrustedInstaller`/`TiWorker` running |
| Visual Studio installer (concurrent) | `dd_BackgroundDownload_*` logs 14:43–15:00:49, final result `Success` at 15:00:49 |
| PowerShell history | `ConsoleHost_history.txt` last written 14:20:28; no debloat keywords found (tool likely GUI/script-driven outside PSReadLine) |
| Scheduled tasks | No debloat-named task found; `SustainabilityTelemetry` present (unrelated) |

**Caution:** the mere presence of these settings proves debloating was applied; it does **not** prove any specific performance effect. Windows Update and the Visual Studio installer were also active at the same time.

---

## 4. Stability observations at investigation time

| Metric | Observation |
|---|---|
| CPU utilisation (2 s samples) | 11.4 %, 8.5 %, 8.0 %, 8.1 %, 10.6 % (14:59) — 8.7 %, 8.4 %, 10.4 % (15:04) |
| Available physical memory | 172 MB (14:58) → 262–291 MB → 304 MB (15:04) → 373–388 MB (15:04 samples) |
| Processes | 297 |
| Page file in use | 820 MB |
| Defender | `AMRunningMode = Not running`, `RealTimeProtectionEnabled = False`, `AntivirusEnabled = False` (recorded only; not changed) |

### Processes observed consuming CPU / memory

| Process | Cumulative CPU (s) | Working set (MB) |
|---|---:|---:|
| `opera` (multiple, incl. one at 461 MB and one at 475 MB WS) | 803 / 641 / 408 | 461 / 157 / 475 |
| `RobloxPlayerBeta` | 584 | 119 |
| `Discord` (multiple) | 148 / 46 | 244 / 31 |
| `OpenCode` / `opencode-cli` | 148 / 137 | 198 |
| `TrustedInstaller` / `TiWorker` (Windows servicing) | — | 1.5 / 18.9 |
| `SearchIndexer` | — | 12.8 |

### Active background work that can interfere with benchmarking

1. **Windows Update servicing** — 11 updates found at 12:59, downloads at 13:04 and 14:45; `TrustedInstaller` and `TiWorker` running; reboot pending.
2. **Appx removal cleanup** — repeated delete retries through 15:00:32.
3. **Visual Studio installer background download** — completed at 15:00:49.
4. **Heavy interactive applications** — Opera GX, Roblox, Discord, Teams, Gemini, Ditto, Edge auto-launch, Google updater, Adobe updater, Nearby Share.

### Stability gate result

**FAILED.** The machine is not in a settled, idle state:

- Windows was not restarted after the debloating changes, and a reboot is pending.
- Servicing/cleanup/installer activity was still occurring minutes before the snapshot.
- Available physical memory (~0.2–0.4 GB) is far below what the 4 MiB / 8 MiB incremental runs need (historical peaks 4,086 MiB and 4,322 MiB).

Per the mission, the benchmark was **not** started. No power-plan, service, Defender, or scheduled-task changes were made to improve conditions.

---

## 5. Environment conclusion

The current machine cannot yield a clean post-debloating baseline yet. Required before Phase 2/3:

1. **Manually restart Windows** (do not let the agent reboot).
2. Let Windows Update / servicing finish and settle after the restart.
3. Close or stop `opera`, `RobloxPlayerBeta`, `Discord`, Teams, and other startup applications so that several GB of physical memory are free.
4. Re-run the Phase 2 stability gate; only then run the controlled benchmarks, sequentially, with the memory checks described in `post_debloat_benchmark_analysis.md`.
