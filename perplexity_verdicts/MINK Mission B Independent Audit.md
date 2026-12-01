# MINK Mission B: Independent Audit (B.1, B.2, B.3)

Repository: https://github.com/infohub135908/mink_files_updated_repo. Audited commit: 7691894f5b177c9bee70117deca9c35ce1c835a2 (Mission B), which is still the HEAD of main as of this audit (checked by fetching origin; no later commit).
Evidence labels: [S] read in source, [P] project-reported/committed CSV, [M] my own measurement (Linux, Python 3.14, not Windows), [E] estimate or reasoning.
Nothing in the repository was modified. My scratch scripts ran from /tmp and the test run left no tracked changes.

## 1. Executive verdict

The existing incremental trainer (bpe_train_fast.py) is a sound correctness baseline for unit-weight, whole-document byte BPE. The reference-equivalence evidence behind it is thin but I found no counterexample in my own differential runs. The rest of Mission B is weaker than reported:

1. The weighted unique-unit trainer (Architecture F) is wrong whenever it actually deduplicates. In 220 of 300 random corpora containing repeated documents, its merge list differs from the reference trained on the expanded corpus [M]. A 3-document, 11-byte counterexample exists (section 3). The report's claim that all candidates produced byte-identical merge lists is false for that case. The committed tests never include a repeated document in a corpus passed to the weighted trainer.
2. The B.1 explanation of why the compact trainer was slow is wrong. The cause is Fraction arithmetic for counts, not array indexing. With integer counts, my compact variant ran in 6.7 s against 6.0 s for the incremental trainer, versus 24.2 s with Fractions (0.5 MiB corpus, Linux) [M]. The architecture comparison therefore never tested the compact layout fairly.
3. The memory model is consistent with the CSV, but the "540 MiB per MiB" figure describes the largest measured point, not a stable constant. Per-MiB memory falls from 688 to 611 to 540 across 1, 4 and 8 MiB while time per MiB rises from 11.5 to 18.5 to 31.7 s [P, derived]. The 8 MiB point was probably affected by memory pressure on an 8 GB host. I cannot establish that from the data.
4. The quality evaluation (B.3) cannot support any conclusion. The held-out set is 533 bytes. The whole "2.2% improvement" is 444 tokens versus 434 tokens [M]. The training data contains 35 distinct byte values, and 11.6% of the held-out bytes use byte values that never occur in training [M].

Verdicts: B.1 CONDITIONALLY COMPLETE, B.2 CONDITIONALLY COMPLETE, B.3 NOT COMPLETE, overall CONDITIONALLY COMPLETE (conditions in section 9). The overall verdict applies to the trainer foundation. B.3 must be carried forward as an open mission, not counted as done.

## 2. Repository and evidence inspected

Source inspection [S]: training.py and its Mission B diff; bpe_train_fast.py (unchanged since the earlier audit, confirmed by diff); bpe_train_compact.py in full; tests/test_bpe_mission_b.py in full; tools/benchmark_bpe_training.py, tools/eval_bpe_quality.py; MISSION_B_FINAL_VERDICT.md, B1 architecture comparison, B1 correctness report, B1 semantics (grep of weighting passages), B2 and B3 reports; BPE_TRAINING_SCALABILITY.csv, BPE_SCALE_8MB.csv, BPE_TRAINING_SMOKE.csv, QUALITY_RESULTS.csv, mission_b/pytest-full-final.log.

Project-reported measurements [P]: all timing and memory values in the CSVs. I checked every number in the B.1 and B.2 tables against the CSV bytes (converted to MiB): they all match. Examples: 721,203,200 B is 687.8 MiB, 4,531,630,080 B is 4,321.7 MiB.

My own measurements [M] (Linux sandbox, Python 3.14; not comparable to your Windows working-set numbers):
- 23 tests in test_bpe_mission_b.py and test_bpe_training.py: 23 passed in 1.74 s. This matches the report's 23 passed.
- 300 random corpora with repeated documents, compared against the reference trainer: incremental 0 mismatches, compact 0 mismatches, weighted 220 mismatches.
- The weighted trainer with its lazy-heap selection replaced by a brute-force argmax over its own counts: 0 mismatches in the same 300 corpora. This isolates the cause.
- Compact trainer with integer counts versus Fractions versus incremental: time and peak RSS at 0.5 MiB.
- Re-run of the B.3 harness with per-vocabulary detail of what the eval set contains.

Not inspected or not reproduced: any Windows run; the 1, 4 and 8 MiB benchmark runs (unsafe on 8 GB and not needed); the full 61-test suite after Mission B. The log in mission_b/pytest-full-final.log still says "59 passed, 109.08s", which is stale (it predates the Mission B tests and was not updated). I did not inspect whether local uncommitted edits exist beyond 7691894 and cannot determine that from GitHub.

Estimates and reasoning [E]: everything about native layouts, projections beyond 8 MiB, and the pre-tokenization trade-offs.

## 3. Mission B.1 audit

### Is the incremental trainer correct?

For unit-weight, whole-document byte BPE, yes as far as I can test. Earlier rounds found 0 mismatches in 420+ random trainings; this round found 0 in 300 corpora with repeated documents plus the earlier 150 adversarial corpora. This is empirical evidence, not proof. Two cautions:

- The lazy heap pushes on every increment and never on decrement. It is correct only because counts move by exactly 1, so a decremented count always equals a value pushed earlier on the way up. This is an unwritten invariant, and it fails the moment any step is larger than 1 (see the weighted trainer below, and domain weights in general). It is also why the trainer's float counts are safe today: domain weights are always 1.0 because `_training_segments` yields only the "general" domain [S]. A hybrid or domain-weighted policy would break it silently.
- Pair counts include overlapping occurrences (in "aaa" the pair is counted twice but only one merge applies). All trainers share this convention, so equivalence tests do not expose it. It is a semantic choice to freeze and document, not a bug.

### Is the equivalence evidence sufficient?

No, for claims beyond the incremental trainer. The committed suite [S] has 13 hand-written cases, a few kilobytes each, all at vocabulary 262 to 330. There is no randomized differential test. The "repeated documents" test (`test_repeated_documents_weighted_exact`) calls only the reference trainer on one document versus three copies, so it never touches the weighted trainer. `test_reference_incremental_compact_weighted_agree` uses three distinct documents, so deduplication collapses nothing. The domain-weights test passes `{"general": 2.0}`, which scales every count uniformly. The report also claims weights 0.8, 1.2, 1.8 and 2.2 were tested; the committed tests contain only 1.0 and 2.0. Reports claim "Merge selection uses `min` over a dict"; the trainers use a heap [S].

`test_hash_seed_determinism` exercises only the reference trainer, not the incremental one.

### The reference as an oracle

It recomputes counts from scratch and shares the specification (tie-break, `_training_segments`, left-to-right application) with the fast trainers. Matching it shows implementation equivalence, not that the specification is the intended one. That is acceptable for an oracle, provided the reports say so. It is too slow to reach corpora where the memory bug would appear (about 11 s at 0.25 MiB [P]).

### Weighted unique-unit trainer: mathematically sound, implemented wrongly

Whole-document weighting is exact under these conditions [E, derived]:
1. Units are independent: no pair spans two units. True for whole documents.
2. Each unit's weight is the integer number of times it occurs (or a common integer scaling of rational weights).
3. The selection key is (weighted count, merged bytes, pair), unchanged.
4. Merge application inside a unit depends only on that unit's own sequence, which holds because application is document-local and left-to-right.
5. Selection sees exact current counts. This is the condition the code violates.

Condition 5 fails because counts change by the unit's weight (for example 2 or 5), not by 1, so a decremented count can be a value that was never pushed. Minimal counterexample found by search [M]:

- Documents: bytes `00 01 02` once and `01 02 00 01` twice, vocabulary 262.
- Reference merges: (3,4), then (4,5), then (260,259).
- Weighted merges: (3,4), then (5,259), then (4,260).
- By hand: after the first merge the counts of (4,5) and (5,259) are both 2, and (4,5) wins the tie on merged bytes `01 02` versus `02 00 01`. The weighted trainer's heap never held an entry for (4,5) at count 2, because it was pushed at counts 1 and 3 only.

Replacing the selection with a brute-force argmax gave 0 mismatches in 300 corpora [M], so counting and merge application are correct and only the heap invariant is broken. The `dedup_ratio` property also returns the constant 0.0 [S]. The weighted trainer is reachable through `TrainingConfig(implementation="weighted")` and is accepted by `load_training_artifact` [S, diff], so a wrong trainer is part of the public path.

For float domain weights, the compact and weighted trainers use `Fraction(value).limit_denominator(10**9)`, which is not the float the reference sums. The report's "exact rational" claim therefore does not mean equal to the reference; only integer weights are equivalent.

### Compact trainer

It is a faithful copy of the incremental logic. Its slowness is from Fraction counts and Fraction heap keys [S, M]. Measured at 0.5 MiB, Linux [M]:

| Variant | Time | Peak RSS |
|---|---|---|
| Incremental | 6.0 to 6.9 s | 340 MiB |
| Compact, Fraction counts (as committed) | 24.2 to 24.6 s | 385 MiB |
| Compact, integer counts | 6.6 to 6.7 s | 334 MiB |

So array storage costs nothing in time and saves only about 2% of peak memory here. That does support the claim that arrays are not the main memory lever. It does not support the report's explanation that "Python-level array indexing is ~4-5x slower". I could not explain why the saving is not larger than 2%; my earlier tracemalloc run put the list-based arrays at about 92 bytes per input byte of 436 after initialization, and I did not trace peak RSS to its source.

### Is occurrence-set memory the primary explanation?

Partly. My earlier measurement (256 KiB, tracemalloc) put the heap at an estimated 195 bytes per position, the largest single item, with occurrence sets and their tuples next. Counting the lazy heap as a separate structure matters: it holds one tuple, one float and one bytes object per increment and shrank only from 262,080 to 241,319 entries over 253 merges. The report names the heap but ranks occurrence sets first. Neither the project nor I have a per-structure breakdown at 1 MiB or above. Treat "occurrence sets dominate" as likely, not demonstrated.

### Selection of the incremental trainer

Correct as a choice, because it is the only candidate that is correct and the others were not built fairly. The reasoning given for it is partly invalid (the compact slowdown) and partly untested (the weighted trainer).

### What to keep as reference

Keep ByteBPETokenizer.train (oracle) and IncrementalBPETrainer (fast baseline for unit weights, with the invariant documented and tested). Keep the artifact digest fix: the manifest digest now excludes wall-clock seconds, which resolves my earlier objection [S, diff].

## 4. Mission B.2 audit

### Measurements against the model

The CSV and report agree numerically. Derived from the CSV [P, arithmetic mine]:

| Corpus | Time per MiB | Memory above a ~55 MiB baseline, per MiB |
|---|---|---|
| 1 MiB | 11.5 s | 633 MiB |
| 4 MiB | 18.5 s | 597 MiB |
| 8 MiB | 31.7 s | 533 MiB |

Memory per MiB falls while time per MiB rises 2.7x. A trainer whose state is one structure per position should show roughly constant bytes per byte. I can think of three explanations and the data cannot separate them: the 8 MiB working set was trimmed by Windows under pressure (4.5 GB peak on an 8 GB host); Python garbage collection and allocator effects growing with object count; or a real change in structure sizes as larger corpora of this generator saturate. The first fits both curves, but I did not measure it. At 0.5 MiB, turning off the garbage collector changed the time by only 3% [M], which does not support the second explanation at small scale and says nothing about 8 MiB.

So "about 540 MiB per MiB" is the ratio at the largest point. The report's conclusion that 16 MiB would exceed 8 GB still holds for any slope above about 470 MiB per MiB (the 4 to 8 MiB slope) [E, derived].

### Other statements to correct

- "All runs produced identical merge lists by construction of the deterministic corpus." The tokenizer hashes differ across 1, 4 and 8 MiB (70cdfa92…, 1c2ec9f9…, 3198ea2a…) [P]. Merge counts are equal; the lists are not.
- The B.2 report says vocabulary scaling beyond 512 was "not measured, time constraints" and attributes it to corpus exhaustion. B.3 trained vocabularies of 512, 1,024, 2,048 and 4,096 on the 819 KB corpus in 10 to 16 s each on my Linux run [M] (time 10.3 s, 14.0 s, 14.4 s, 15.6 s). That is a ready-made scaling data point (15x more merges cost 1.5x the time at that corpus size) that the project did not use. It does not say anything about memory at higher vocabularies.
- The first Mission B CSV had two repeats per configuration and a reference-trainer row at 0.25 MiB. The Mission B commit overwrote it with single runs, so the repeat-hash evidence and the 0.25 MiB reference comparison from the earlier CSV are gone. Equal hashes across the three implementations at 1 and 4 MiB remain in the CSV (the weighted and compact trainers matching there is expected, since no duplicates exist).

### Is 8 MiB enough to call the design non-scalable?

Yes, for this implementation on this host. Three points show that memory is proportional to input bytes with a large constant, and extrapolating to even 100 MiB lands far above 8 GB. The project correctly separates "maximum safely measured" (8 MiB) from capacity, and correctly refused to try larger sizes. I would not describe the result as a proof of non-scalability for the algorithm. It is a measurement of one data layout.

### Methodology

Fresh subprocess per run [S]; identical corpus fingerprints and merge counts across implementations [P]; memory is `peak_wset` throughout [P, consistent with the benchmark helper]. The synthetic corpus draws from 34 words and 8 punctuation marks, which inflates repetition and says nothing about real memory behaviour at 8K to 48K vocabularies. Vocabulary 512 exercises only 253 merges, which is too few to expose late-merge costs (many small occurrence lists, many tied counts, heap growth proportional to updates).

### Vocabulary 16K to 48K

I have no measurement. Reasoning [E]: total occurrence updates are bounded by the corpus size, so later merges are cheap per merge, but heap entries scale with total updates and are never freed, and tie-break decisions dominate later merges on small corpora. A real corpus is needed before a scaling statement.

### Checkpointing, streaming, chunk boundaries

- Checkpointing is not a blocker at 8 MiB (the longest run was 254 s). It becomes necessary once runs take hours. Replaying the merge prefix is the right strategy: merges are a deterministic sequence, so recovering means re-applying k stored merges to the corpus, which costs one pass per merge on a linear-time structure, far cheaper than retraining. It requires the corpus to be re-readable and its fingerprint to match.
- Bounded ingestion is essential before scaling beyond RAM, but it is a trainer-layout issue first: the trainer constructor consumes the whole corpus into memory regardless of how files are read, so streaming only the reader changes nothing about peak memory. DirectoryCorpus reads whole files with `read_bytes()` [S].
- Chunk size should be a physical I/O parameter only. The logical document (the unit across which pairs may not form) must be defined independently, for example by file or by a fixed document-splitting policy that is recorded in the artifact and its fingerprint. Today `chunk_bytes` redefines document boundaries, which changes pair statistics at each cut and is not recorded as an objective in the artifact [S].

### Realistic corpus progression for this host

With the current trainer, stay under about 6 MiB and enforce a memory guard that aborts at a fixed ceiling (about 5.5 GB). For any replacement trainer, grow by 4x steps (4, 16, 64 MiB) with a hard abort and a bytes-per-input-byte report at each step, and stop growth when the next step's projected memory (current slope times 4) exceeds the ceiling. Do not jump to 100 MiB or 1 GiB on the current layout.

## 5. Mission B.3 audit

### What the evaluation contains [S, M]

- Training: 400 documents of 2,048 bytes, each an i.i.d. draw from 41 lowercase words joined by 10 punctuation strings. The corpus has only 35 distinct byte values [M].
- Held-out: 8 hand-written snippets totalling 533 bytes [M].
- 62 of the 533 held-out bytes (11.6%) have a byte value that never occurs in training [M].

### What the numbers actually show

- Token counts on the held-out set: 444 at vocabulary 512, 439 at 1,024, 436 at 2,048, 434 at 4,096 [M, reproduces the CSV: 444/533 = 0.8330]. The 2.2% improvement is 10 tokens. Seven snippets are unchanged or nearly so; essentially all of the movement is in two snippets (Python and math text built from the training words).
- Of the 88 vocabulary entries "used" at every size, 27 are multi-byte pieces and the rest are raw bytes [M]. Utilization is computed as used entries divided by vocabulary size, with raw bytes counted as used. The 17.19% at 512 is therefore dominated by raw bytes, and the fall to 2.17% at 4,096 mostly shows that the extra merges are word pairs from the synthetic generator that the held-out text does not contain. It says nothing about real vocabulary quality.
- Why gains stop: from 512 to 4,096 the trainer learns random word combinations of the generator (memorization of an i.i.d. source). No held-out text can use them. The report's statement that "diminishing returns set in well before 1024" describes the generator, not the vocabulary-size effect.
- Round-trip: I verified encode/decode round trip on all 8 snippets at all four sizes [M]. This part holds.

### Answers to your questions

- Scientifically meaningful? No. Eight snippets of 533 bytes give no confidence interval worth stating, the training and held-out distributions barely overlap, and no leakage analysis is needed because they hardly share content. Document-level separation is claimed, but the eval words were drawn from the same word list in several snippets (async, fetch, response, process), which is the only reason merges help at all.
- 17.19% at vocabulary 512: not a signal of a problem; it is an artifact of what is counted and of eval size.
- Representative of MINK's domains? No. No C, C++, C#, Java, TypeScript, Go, Rust, PowerShell, HTML, Unicode, long paths, minified code or scientific text appear.
- Is 512 a defensible baseline? As a placeholder for tests, yes. It is not a vocabulary recommendation and the report rightly refuses to make one. No larger vocabulary can be recommended either.

### Metrics to add (tokenizer-only, not model quality)

Bytes per token and tokens per byte with bootstrap intervals over documents; per-domain strata (each target language, shell, assembly, HTML/CSS, math, Unicode scripts, scientific text, paths, minified code, stack traces); identifier fragmentation (tokens per identifier at the 50th, 90th and 99th percentiles); path and URL fragmentation; fraction of bytes covered by raw-byte fallback; per-token held-out frequency distribution and the share of vocabulary never used on a held-out set that is large enough (hundreds of MB would make utilization meaningful; rare tokens in a big vocabulary are expected, so use it only with a distribution of frequencies); train versus held-out gap per size; encode/decode round-trip on random bytes and invalid UTF-8. Tokenizer compression does not establish model perplexity, BPB or reasoning quality; only a model trained at matched original bytes can compare vocabularies on those.

Candidate sizes to evaluate once real data exists: 8K, 16K, 24K, 32K, 40K, 48K, as you listed. Train once at the largest size and truncate the merge list to obtain the smaller ones, which is exact for BPE trained on the same corpus.

## 6. Architecture recommendation

Ranked by evidence and expected benefit; "prototype" means worth building, "theoretical" means unmeasured.

1. Prototype first: unit-weight, whole-document trainer with a packed layout and a corrected heap. Per-document typed arrays (32-bit token IDs, int32 prev/next or an alive bitmap with a skip structure), occurrence references packed into 64-bit integers (SentencePiece's own trainer packs sentence ID and symbol indices into a `uint64_t` position, held in an ordered set, though with 16-bit limits on left/right that would not suit long documents [SentencePiece trainer header](https://github.com/google/sentencepiece/blob/master/src/bpe_model_trainer.h)), append-only arena lists per pair, and a heap keyed on distinct pairs with generation counters, re-pushed on count change or revalidated at pop. The Zouhar et al. algorithm (linked list, per-pair position sets, max heap) gives the asymptotics [Zouhar et al.](https://aclanthology.org/2023.findings-acl.38.pdf). Expected 40 to 60 bytes per input byte [E]; this would move the ceiling from about 8 MiB to roughly 100 MiB on 8 GB, not to 1 GiB. A native implementation matters here: pure Python cannot hold millions of 8-byte references without per-object overhead, and the measured Python slowdown for array-backed code at 0.5 MiB was none (6.6 s versus 6.0 s), so the point of going native is memory and speed, not the array type.
2. Prototype in parallel: fix and test the weighted trainer, but treat it as a separate objective with narrow value. Exact duplicate aggregation helps only when whole documents repeat. A cleaned technical corpus will usually have been deduplicated at document level already, so expect little gain. Near-duplicate aggregation is not exact and changes the objective. Real gains come from weighting unique pre-tokens, which requires pre-tokenization (item 3).
3. Decide, then prototype: a deterministic pre-tokenizer as a separate, versioned training objective. It would make weighted unique units valuable (the HF trainer keeps a map of unique words with counts and a position index per pair, and re-pushes stale heap entries [HF trainer source](https://github.com/huggingface/tokenizers/blob/main/tokenizers/src/models/bpe/trainer.rs)). The cost is that merges cannot cross pre-token boundaries, which forbids tokens such as `->`-with-space combinations, multi-word idioms, shell pipelines, path separators plus names, and arbitrary binary sequences unless the splitter has an exact-fallback rule. Dagan et al. report that pre-tokenization choices change compression and downstream behaviour [Dagan et al.](https://arxiv.org/html/2402.01035); I did not use their numbers. Required controls: a pre-tokenizer version and a hash of its specification stored in the artifact and in the fingerprint; a byte-exact round trip proof for arbitrary bytes (fallback unit for anything the rules do not cover); a held-out comparison against whole-document BPE on every target domain before adopting it. Do not replace whole-document BPE silently.
4. Hybrid text/structure policies: theoretical. They combine the risks of item 3 with unmeasured benefit. Do not build before item 3 is measured.
5. Memory-mapped arrays: a spill option for the position arrays only. Merge updates touch positions scattered across pairs, so on an HDD the long tail of merges would be dominated by random I/O. Memory mapping does not reduce the number of live structures; it moves them to disk. Not recommended as an architecture.
6. External-memory or partitioned training: do not pursue. Exact BPE needs the current counts after every merge; a per-merge scan of a 10 GB corpus at HDD speed costs on the order of an hour per pass at 120 MB/s [E], times tens of thousands of merges. Partitioned counting is useful only for building the initial unique-unit table.
7. Parallelism: initial counting and applying a chosen merge across disjoint units can be parallel; the choice of the next merge is sequential. Determinism holds if counts are integers and a single thread selects. This is a later optimization, as HF's trainer uses it [HF trainer source](https://github.com/huggingface/tokenizers/blob/main/tokenizers/src/models/bpe/trainer.rs).
8. GPU: no evidence of a demonstrated GPU-parallel workload; do not pursue.

Data structure notes for item 1 (all [E], none implemented here):
- Arena or CSR occurrence storage: CSR is natural for the initial pair-to-position index, which is built once. Pairs created by merges need appended lists, so use a chunked arena with per-pair head and tail. Stale entries are validated at use, as in SentencePiece's trainer and in the lazy-deletion scheme used by the nlcodec-style algorithm (its dirty map applies decrements on pop) described in [this SentencePiece pull request](https://github.com/google/sentencepiece/pull/1208).
- Indexed heap: gives exact decrease-key and removes stale entries, at the price of position tracking per heap element. Lazy heap with generation counters is simpler and keeps heap size at distinct pairs plus recent changes if it re-pushes only when a popped entry is stale. Either is exact provided the invariant is enforced; the current "push on increment only" rule is not enough for weights above 1.
- Use integer counts everywhere. Floats and Fractions in the merge decision are both avoidable.
- Native language: Rust or C++ would both work. The project reports no compiler on the host; I could not check that, but zig's C/C++ toolchain and Numba are installable through pip without administrator rights [unverified here]. Keep corpus reading, artifact writing and the oracle in Python; make only the trainer core native.

## 7. Critical findings

BLOCKING (for closing B.1 as stated)
1. Weighted trainer produces wrong merge lists when it deduplicates (bpe_train_compact.py, `WeightedUnitBPETrainer`, inherited `_offer` and `_best`; reproduced in 220 of 300 corpora and the 11-byte counterexample above). It is selectable through `TrainingConfig(implementation="weighted")` in training.py and accepted when loading artifacts. Disable or remove it from the public path until fixed and tested, and correct B.1 claims that say all candidates are exact.
2. The B.1 compact versus incremental comparison is confounded by Fraction counts (bpe_train_compact.py `counts` and `doc_weights`). The "array indexing is slower" conclusion is unsupported. Either rerun with integer counts or delete the conclusion.

IMPORTANT BUT NON-BLOCKING
3. No randomized differential tests and no repeated-document test of the weighted trainer; MISSION_B1_CORRECTNESS_REPORT.md lists weights (0.8, 1.2, 1.8, 2.2) and repeated-document exactness that the committed tests do not exercise (tests/test_bpe_mission_b.py).
4. The lazy-heap invariant (unit steps only) is undocumented and untested (bpe_train_fast.py). Add a test that fails for any weight above 1.
5. B.2 report errors: "identical merge lists" across corpus sizes (the hashes differ); "540 MiB per MiB" as a constant; vocabulary scaling "not measured" while B.3 trained four sizes. Timing and memory per MiB are not linear, and the 8 MiB point may be affected by memory pressure; measure committed memory or pagefile usage with it.
6. B.3 conclusions are unsupported (eval set of 533 bytes, 35-byte-value training distribution, utilization counting raw bytes as used). The report is honest in declining a recommendation, but its "diminishing returns" statement is an artifact.
7. The Mission B commit overwrote BPE_TRAINING_SCALABILITY.csv, dropping the repeat rows and the 0.25 MiB reference comparison, and changed a Mission A evidence file (RANDOM_ACCESS_SCALING.csv) as a side effect of running tests. mission_b/pytest-full-final.log is stale (59 passed, 109.08 s).
8. Repository-state text in MISSION_B_FINAL_VERDICT.md ("not committed; no push") is stale: all listed Mission B files are present in 7691894 on GitHub. A report cannot know its own commit, so state the commit hash after committing, not before.
9. Float versus Fraction domain weights are not equal semantics; only integer weights are equivalent to the reference.

OPTIONAL
10. Compiled `__pycache__` files remain tracked in the repository (about 130 files in the latest diff). Add them to .gitignore and remove from tracking.
11. Add a memory guard (abort at a fixed ceiling) to the benchmark harness so growth tests cannot freeze the host.
12. Record chunking and any future pre-tokenizer in the artifact's training section, not only in the fingerprint.

Should compact and weighted trainers stay? Remove compact: after the Fraction issue it adds nothing and its integer variant is not materially better than the incremental trainer. Keep weighted only as an experimental module, outside the public implementation list, with the counterexample as a regression test, until a corrected version exists and a real corpus shows duplicates worth aggregating. Maintainability argues against keeping two near-identical copies of the merge loop.

## 8. Recommended next engineering step

One task: build and validate an integer-count, packed-layout, unit-weight trainer with a corrected heap, and a randomized differential harness against the oracle, before touching any other design question.

Concretely, in order:
1. Write the differential harness: random and adversarial corpora (runs, small alphabets, many tiny documents, repeated documents, vocab up to several thousand), comparing every trainer against the reference, plus the 11-byte counterexample as a fixed regression test. This is cheap and pays off immediately because it would have caught the weighted bug.
2. Fix the heap rule in a copy of the incremental trainer (push on every count change, or revalidate at pop) and show that unit-weight results are unchanged and weighted results now match.
3. Build the packed layout at small scale and report bytes per input byte by structure at 1 and 4 MiB, with a memory guard.

Evidence that the approach works: identical merge lists on the full randomized suite; measured bytes per input byte at least 8 to 10 times lower than the current 530 to 630 (a target I am proposing, not a measured result); training time at 4 MiB not slower than the current 74 s; and linear memory growth confirmed across 1, 4 and 16 MiB under the guard. If the packed prototype does not reach roughly 60 bytes per byte, reassess before investing in a native port.

In parallel and independent of the trainer, assemble a real held-out corpus for B.3 from data you are allowed to use (no MICROCORE, no pretrained artifacts), so the quality metrics in section 5 can be run on something meaningful.

## 9. Final vote

- Mission B.1: CONDITIONALLY COMPLETE. The selection of the incremental trainer is right and the semantics, artifact digest fix and determinism work are real. Conditions: remove or fix the weighted trainer and correct the exactness and compact-slowdown claims.
- Mission B.2: CONDITIONALLY COMPLETE. The measurements are accurate and honestly bounded at 8 MiB. Conditions: correct the misstatements listed in section 4, and add the vocabulary-scaling data that already exists.
- Mission B.3: NOT COMPLETE. The harness exists, but nothing it produced supports a vocabulary or quality finding. Carry it forward as an open mission that needs a real held-out corpus.
- Overall Mission B: MISSION B, CONDITIONALLY COMPLETE, applying to the trainer foundation only, with B.3 explicitly carried forward as unfinished.

Is the foundation sound? The reference and the unit-weight incremental trainer are a sound correctness baseline. The project has not yet built a scalable trainer; it has measured, correctly, that the current layout does not scale, and misdiagnosed two of the three experiments around it.

## 10. Confidence

High on the weighted-trainer defect (reproduced, minimized, hand-checked, root cause isolated by replacement), on the Fraction slowdown (direct measurement), on CSV-to-report agreement, and on the B.3 findings (re-run on the project's own harness). Medium on the memory model beyond 4 MiB and on the cause of the 8 MiB behaviour (no Windows run, one data point). Low on any projection of a native design (no implementation exists). I did not run any benchmark above 0.5 MiB, nothing on Windows, and no full-suite run after Mission B.

## Sources

- Zouhar et al., A Formal Perspective on Byte-Pair Encoding: https://aclanthology.org/2023.findings-acl.38.pdf
- Hugging Face tokenizers BPE trainer: https://github.com/huggingface/tokenizers/blob/main/tokenizers/src/models/bpe/trainer.rs
- SentencePiece BPE trainer header: https://github.com/google/sentencepiece/blob/master/src/bpe_model_trainer.h
- SentencePiece pull request 1208 (heap, linked list, lazy deletion): https://github.com/google/sentencepiece/pull/1208
- Dagan et al., tokenization effects: https://arxiv.org/html/2402.01035
