# MINK Independent Technical Review: Mission A.2, Mission B, and the Mission B.1 Decision

Repository inspected: https://github.com/infohub135908/mink_files_updated_repo, HEAD 95a7966 (cloned in the sandbox).
Labels used throughout: [M] measured by the project (committed CSV), [M-me] measured by me in this review, [S] read in source, [E] my estimate or extrapolation, [R] researched source.

## Scope and limits of this audit

- Inspected: tokenizer/src/mink_tokenizer/{storage,streaming,training,bpe_train_fast}.py, tests/test_bpe_training.py, tools/benchmark_bpe_training.py, benchmarks/mission_a2/*.csv, benchmarks/mission_b/*.csv, MISSION_B_REPORT.md, MISSION_FINAL_VERDICT.md, and the A.2 report grep results.
- Not inspected or not re-run: I did not re-run the 59-test A.2 suite or the 10-test Mission B suite in this round, so "59 passed" and "10 passed" are the project's claims. I did not read every failpoint test body. I did not read MISSION_A2_TEST_MATRIX.md in full. I have no Windows machine; all my own measurements are Linux, Python 3.14, and must not be read as Windows working-set numbers.
- Repository history is two commits made four minutes apart (an initial commit, then "Upload full mink workspace tree"). There is no history to audit; I could not verify when or how results were produced.
- bpe_train_fast.py is byte-identical to the version I audited in the previous round [M-me, diff]. Mission B did not change the trainer algorithm. It wrapped it (corpus abstraction, fingerprint, artifact, CLI, benchmark).

## I. Executive Verdict

- Mission A.2: CONDITIONALLY COMPLETE. The documented guarantees are real and the design is sound. The conditions are small and listed in section II.
- Mission B: CONDITIONALLY COMPLETE as a deterministic, reference-compatible prototype wrapper. The status label "PERFORMANCE VALIDATED" is not accepted. What was measured is that the trainer does not scale: about 600 bytes of working set per input byte, linear in corpus size.
- Trainer architecture: HYBRID REDESIGN. Keep the semantics (pair counts, tie-break rule, document boundaries) and the reference trainer as the oracle. Replace the data layout and add a weighted unique-sequence stage.
- Is it a sound foundation? The algorithm is sound as a specification and as a correctness oracle. The data layout is not a foundation for anything beyond roughly 10 MB on your 8 GB machine.
- Python-only or deeper? Both. The Python object overhead is a large constant factor (about 8x to 20x). The deeper problem is that memory is proportional to total corpus bytes, because every byte position gets an array slot, an occurrence entry and a heap entry, with no deduplication. A native port alone moves 600 B/byte to maybe 30 to 60 B/byte [E]. That still does not reach 10 GiB on 8 GB RAM.
- Can a more efficient trainer keep exact merge equivalence? Yes, for the same training units. Typed arrays, CSR occurrence lists, lazy heaps and weighted unique sequences are all exact. Introducing a pre-tokenizer is not exact relative to today's objective. It is an objective change, and must be declared and versioned.
- Mission B.1 is the right next mission, with a different shape from "memory-efficient native trainer" alone. It must be a comparative experiment with a semantics decision gate first. Section VIII.

## II. Mission A.2 Audit

Judged against documented guarantees only. Power-loss durability, directory fsync, per-document ID checksums in the commit log, universal throughput and multi-host are accepted non-claims.

### What holds up [S]

- Commit protocol: data files are fsynced, then a hash-chained commit record is appended and fsynced. Recovery truncates files to the last valid commit. A torn commit-log tail is detected by hash and sequence checks. This is a correct write-ahead pattern for process-crash safety.
- The SQLite catalog is derived, not authoritative. Resume deletes it and rebuilds it from index.jsonl. The PRAGMAs (journal_mode OFF, synchronous OFF, 8 MB cache) are acceptable only because of that, and the code treats it that way. Good.
- index.off is also derived and can be rebuilt from the JSONL index. Its agreement with the JSONL is checked record by record in validation and again on each lookup.
- Resume replays the source prefix sequentially against the index with a chained hash. Content change, reorder, insert, remove, ID change and truncation reject. The CSV confirms rejection at the first mismatch (replay of 6 to 50 records out of 60) [M].
- The lock is an OS lock (msvcrt byte-range lock on Windows, flock on POSIX), not PID-based. That removes the PID reuse and stale-lock problems I flagged earlier.
- Shard IDs reject Windows reserved names and dotted IDs.

### Claim checks

| Claim | Verdict | Evidence |
|---|---|---|
| O(log N) uniqueness insert | Plausible, not measured as such. SQLite B-tree insert is O(log N). Measured write time 500 to 4,000 documents is near-linear: 0.132 s to 0.862 s, 6.5x for 8x documents [M]. You cannot distinguish N from N log N at that range. | benchmarks/mission_a2 index-scaling CSV |
| Random access reads one index record | Supported. 103 lookups read 103 offset records and 103 JSONL lines at 500, 2,000 and 8,000 documents. 1,000 lookups read 32,000 offset bytes [M]. | RANDOM_ACCESS_SCALING.csv, memory CSV |
| Bounded working set | Supported at the tested sizes only. Write 63.9 vs 63.1 MiB, verify 54.8 vs 56.0, iterate 74.1 vs 78.6 for 64 vs 512 MiB [M]. Two data points, 8x apart. Iterate rises 4.5 MiB. That is not evidence of a ceiling at 10 GiB or 10^8 documents. | memory CSV |
| Resume cost is sequential | Supported, but it is O(prefix) every time. Resume rehashes every source document and rebuilds the whole SQLite catalog. | _validate_index, verify_source_prefix [S] |

### Findings

1. Cold random access is not O(1). get_document calls verify() first if the shard has not been verified in that process. verify() hashes every file and rebuilds the uniqueness catalog. The committed memory CSV shows this: the verification inside the lookup phase took 0.374 s at 64 MiB and 2.74 s at 512 MiB [M], while the 1,000 lookups themselves cost roughly 0.7 ms each at 512 MiB (3.43 s total minus 2.74 s) [M-me, derived]. Lookup counters are reset after verification, so the "exactly 1,000 records" statistic is true but hides an O(shard) cost per reader open. For a data loader with many worker processes, each opening a reader, this is a real cost. At roughly 5.4 s/GB of verification [E, linear from the two points], a 100 GB shard would cost on the order of 9 minutes per cold open. This does not break the documented guarantee; it limits the "O(1) random access" statement to an already-verified reader. Add a trusted-open mode keyed on the seal, or document the cost.
2. Sealing blesses whatever is on disk. close() hashes ids.bin and the other files at the end. A committed ids.bin region that was corrupted after its fsync and before close() is sealed as valid, because commit records hold only lengths, not content hashes. This is the acknowledged per-document checksum gap; I am only pointing out its concrete consequence. It is not a reason to downgrade.
3. Resume checks a prefix, not tokens. The source prefix is verified against the chain, but the token IDs already in ids.bin are trusted. If the tokenizer changes between sessions, the config check (tokenizer hash) guards that. I read _check_config only by its call site; I did not verify its contents.
4. The benchmark corpus is nearly incompressible. 67,043,162 tokens for 67,108,864 source bytes is 0.9990 tokens per byte, and the shard is 2.02x the source size [M]. The memory result does not exercise token-heavy documents, long documents or many small documents. Documents are 16 KiB; at 8 KiB or 1 KiB the index would dominate. The largest document count in a memory run is 32,768.
5. Throughput is low and should be stated plainly: 0.65 to 0.70 MB/s write with commits every 64 documents, 512 MiB in 832 s [M]. The per-document default commit interval of 1 (four fsyncs per document) is the worst case and is not what the memory benchmark used.
6. Report inconsistency. MISSION_A2_REPORT.md and MISSION_FINAL_VERDICT.md quote 500 to 4,000 document write times of 0.296 s and 1.774 s and verify at 52,623 docs/s. The committed index-scaling CSV shows 0.132 s and 0.862 s and 54,884 docs/s [M]. Both cannot describe the same run. I can't tell which is stale. Reconcile or label the run.
7. Debugging scaffolding in the tree (test_pid_9208.py, test_acquire_debug.py, test_lock_reclaim2.py by name). I did not read them. Remove or rename them before treating the test count as meaningful.
8. Windows-only byte-range lock uses msvcrt.locking on one byte after padding the file to 512 bytes. I could not test this on Windows. The lock tests passed on your machine per your report; I take that as claimed, not verified.

### Verdict

CONDITIONALLY COMPLETE. Conditions: (a) reconcile the report and CSV numbers, (b) state that cold random access includes full verification, or add a trusted-open path, (c) delete debugging tests, (d) add at least one scaling point above 32,768 documents with small documents (for example 1 KiB documents, 1M documents) before claiming index scaling. None needs a redesign.

## III. Mission B Audit

### What was delivered [S]

A TrainingConfig (vocab size and implementation only), corpus protocol, boundary-sensitive fingerprint, canonical-JSON artifact with manifest digest and atomic write, a benchmark harness that runs each configuration in a fresh subprocess twice and requires identical hashes, and ten tests. The algorithm is the previously audited IncrementalBPETrainer.

### Evidence quality

- Reference equivalence in the committed tests: one 24-document synthetic corpus plus four permutation documents at vocab 320. The benchmark CSV adds equality of tokenizer hash between reference and incremental at 0.25 MiB, vocab 512 [M]. There is no equivalence evidence at 1 MiB or above, none with self-overlapping runs or tiny alphabets in the committed tests, and none above vocab 512.
- My independent check: 150 random adversarial corpora (single-byte runs, Fibonacci strings, binary alphabets, many small and empty documents, vocab 262 to 400), comparing incremental against reference [M-me]. 86 completed and all 86 matched. 0 mismatches. The other 64 raised "trainer produced vocabulary size X, expected Y" because the corpus ran out of pairs before reaching the target. That is fail-closed behavior, and a reasonable one, but it means low-entropy corpora cannot reach large vocabularies and the caller must handle that.
- Earlier, I checked 420+ random trainings and 4,800 merge selections on the previous commit with no deviation. Those results support the claim that the algorithm is correct on small inputs. They do not prove it on large or adversarial ones.

### Algorithm soundness review [S plus M-me]

- Pair accounting: each adjacent pair within a document is counted; documents never merge across boundaries. Self-overlapping pairs (for example "aaa") are handled; the fuzz includes long single-byte runs and passed.
- Occurrence index: a dict of pair to a set of (document, position) tuples; merge application iterates sorted(occurrences) each merge. Sorting makes processing order deterministic and left-to-right inside each document, which is what overlapping-pair semantics require.
- Heap: a push on every increment, no push on decrement, stale entries are skipped by comparing against the current count. The correctness depends on an invariant: every pair with a positive current count has a heap entry at that count. Increments always push, and a decrement lowers a count to a value that was previously pushed (because counts moved up through every integer). In my earlier run that invariant held with 0 missing entries over 12,000 merges. It is a real invariant, but it is undocumented, and it holds only because counts are integers changed by one per push. Any future change to weighted counts, batched updates or float weights would silently break it. The code does use floats for counts. Integers below 2^53 are exact, so this is safe today. With weighted unique-sequence tables it stays safe only if weights are summed as integers.
- Tie-breaking: heap key is (negative count, merged byte string, pair). That is a total deterministic order that does not depend on dict or set iteration. Good. Note the tie-break compares the concatenated bytes, so two different pairs that produce the same merged bytes are ordered by pair IDs. Fine.
- Could it produce incorrect merges on larger corpora despite passing tests? I found no mechanism for incorrectness. I cannot rule it out above vocab 512 and above 4 MiB, because nobody ran that comparison, and the reference is too slow to run there on your machine (about 11 s for 0.25 MiB at 253 merges [M]). Uncertain, and it must be tested in B.1 with a faster independent oracle.
- Worst-case runtime: each merge touches the occurrence set of one pair, so total update work is bounded by sum of occurrence counts over merges, plus heap operations. Theory (Zouhar et al.) gives O(N log M) for linked-list plus heap with per-merge position lists [R: https://aclanthology.org/2023.findings-acl.38.pdf]. This code adds sorted() over each occurrence set, which makes each merge O(k log k). Worst case is still near N log N overall, but the constants are measured: 16.5 s per MiB at 4 MiB [M] with only 253 merges. I did not measure behavior at 48K merges and cannot extrapolate it. Later merges have far fewer occurrences, so cost per merge falls, but the cost of heap growth does not.
- Worst-case memory: unbounded in corpus size, linear in bytes with a large constant, section IV.

### Other findings

- SyntheticCorpus draws from 34 words and 8 punctuation marks. A 4 MiB synthetic corpus contains very few distinct word-level units. It maximizes how much a unique-word table would help, and it says nothing about real corpora. Using it to show "training time" is fine for regression testing, not for architecture decisions.
- DirectoryCorpus chunk_bytes silently cuts files at fixed offsets and treats each chunk as a document. This changes pair statistics at cut points, and the encoder later sees uncut documents. It is a semantics decision, and it should be recorded in the artifact. The artifact has no pre-tokenizer or chunking record.
- The artifact's manifest digest includes wall-clock training seconds [S, as I read training.py]. So artifact file hashes differ between runs of the same training even though the tokenizer hash is identical. If you use the file hash for reproducibility claims, it will fail. Use tokenizer_hash plus corpus_fingerprint.
- Train time scales slightly super-linearly: 2.8 s at 0.25 MiB, 12.4 s at 1 MiB, about 66 s at 4 MiB [M], which is 11, 12.4 and 16.5 s per MiB.
- The status label "PERFORMANCE VALIDATED" is not supported. The measured performance is 60 to 98 KB/s and about 600 B/byte. The report itself says memory grows with corpus size and that production readiness is not claimed. That honesty is good; the label contradicts it.

### Verdict

CONDITIONALLY COMPLETE as a prototype wrapper and oracle. INCOMPLETE as a scalable trainer, which Mission B did not claim to be.

## IV. Root Cause of Memory Amplification

### Measured by the project [M]

| Corpus | Peak working set | Above baseline (about 55 to 60 MB; reference trainer at 0.25 MiB is 59.5 MB) | Per input byte |
|---|---|---|---|
| 0.25 MiB | 217 to 221 MB | about 160 MB | about 610 B |
| 1 MiB | 721 MB | about 665 MB | about 635 B |
| 4 MiB | 2,569 to 2,574 MB | about 2,515 MB | about 600 B |

The ratio is flat at 600 to 635 B per byte. Memory is linear in corpus size, not super-linear.

### Measured by me [M-me, tracemalloc, Linux, Python 3.14, 256 KiB, 64 documents of 4 KiB]

| Stage | Bytes | Per input byte |
|---|---|---|
| After constructing trainer arrays (values, prev, next, alive flags as Python lists) | 24.2 MB | 92 |
| After initialization (counts, occurrence sets, heap) | 114.3 MB | 436 |
| Peak during merging | 140.3 MB | 535 |

Initialization components [M-me for counts, E for sizes extrapolated from a 2,000-entry sample of heap tuples]:

- Heap: 262,080 entries at init, one per adjacent position, because every increment pushes. Estimated about 51 MB, about 195 B per entry (tuple of negative float count, bytes object, pair tuple). This is the largest single item, about 45 percent of post-init memory.
- Occurrence sets: 262,080 (document, position) entries. Set and dict containers alone about 12 MB; the tuple and integer objects for each entry are the remainder of about 27 MB of residual. I did not separate tuples from ints exactly.
- Sequence arrays: 92 B per byte. A Python list slot is 8 B; small integers are cached but IDs above 256 are separate 28 B objects. Four parallel lists plus doc structures account for this.
- Distinct pairs: only 330 at init. The count table is negligible. The memory is per position, not per distinct pair.
- The heap barely shrinks during training: 262,080 entries at init, 241,319 after 253 merges. Stale entries are only popped when they reach the top, and almost never do.

### Interpretation

- The 8 to 20x gap between the 600 B/byte and a native layout is Python object overhead. A packed layout needs roughly 4 B ID, 4 B prev, 4 B next, plus an occurrence reference of 8 B and a heap entry of 16 to 24 B, so roughly 40 to 60 B per byte [E]. I did not build or measure this.
- The deeper cause is the per-position design: heap pushes per position, occurrence per position, no deduplication. Even at 50 B per byte, 10 GiB of input needs 500 GB. This does not fit memory, mapped or not, without changing the data model.
- The heap growth is structural. An increment-push heap holds up to O(total edge additions) entries. The HF trainer instead holds one entry per distinct pair and re-pushes when a stale count is found at the top [R: https://github.com/huggingface/tokenizers/blob/main/tokenizers/src/models/bpe/trainer.rs]. That bounds the heap by distinct pairs, not positions.
- Projection [E, linear extrapolation of a measured linear trend, not a measurement]: on your 8 GB machine, with about 6 GB usable, the current trainer tops out near 10 MB of corpus. 100 MiB would need about 60 GB; 1 GiB about 600 GB.

## V. Alternative Architecture Research

Sources actually read this project: Zouhar et al., "A Formal Perspective on Byte-Pair Encoding" [R: https://aclanthology.org/2023.findings-acl.38.pdf]; the Hugging Face tokenizers BPE trainer source [R: https://github.com/huggingface/tokenizers/blob/main/tokenizers/src/models/bpe/trainer.rs]; Dagan et al. on tokenizer design and pre-tokenization [R: https://arxiv.org/html/2402.01035]. I did not fetch NumPy memmap or Windows file-mapping documentation, or the SentencePiece, minbpe, tiktoken or rs-bpe sources this round. Statements about those are from general knowledge and are marked [unverified].

### A. Optimized in-memory (typed arrays, CSR occurrences, lazy heap)

- Exact: yes, if the tie-break key and left-to-right overlap resolution are kept.
- Layout: uint32 symbol array with doubly linked prev/next as int32, document-boundary sentinels; per-pair occurrence lists as integer-packed positions in a growing arena or CSR built at initialization and appended to as merges create new pairs; heap of distinct pairs with lazy stale re-push (HF style).
- Zouhar et al. give O(N log M) with this structure and show that deduplicating unique tokens gives a speedup by the ratio of total to unique tokens [R].
- Memory: roughly 40 to 60 B per position [E]. Fits about 100 MiB comfortably (5 to 6 GB is the limit near 100 to 150 MiB on your machine) and does not fit 1 GiB.
- Windows: no issue. AMD: irrelevant.

### B. Memory-mapped

- Putting the position arrays and occurrence lists in memory-mapped files is exact and simple. The access pattern is the problem: merge updates touch positions scattered across the file in the order of the pair's occurrence list, which is sorted by position within each pair but random across pairs. On a hard disk, random 4 KiB faults cost milliseconds each. I did not measure it on your drive. Page-cache behavior on Windows with an 8 GB machine will depend on other processes; I have no measurement.
- Memory mapping does not reduce the required working set for the heap and counts. Mapping converts a RAM shortage into disk thrash.
- Verdict: usable for the linked-list arrays if accesses are mostly sequential (first merges), poor for the long tail. Treat as a spill option, not an architecture.

### C. External-memory (sort-based pair counting, batched updates)

- Exact approach: per merge, stream the whole sequence file, apply the merge, emit pair deltas, sort and aggregate. This costs a full pass per merge. At 10 GB and 48K merges that is hundreds of terabytes of I/O. At about 120 MB/s [E, typical HDD] that is about 46 days, which I computed earlier and still stand by as an estimate. Rejected as a per-merge design.
- Batched variant: apply many merges per pass. This is not exact, because a merge's count depends on earlier merges in the same batch. A variant that is exact: process a block with local in-memory training of only the top K candidate pairs, verify with global counts. This becomes complicated and I do not recommend it as a first step.
- Partitioned counting across multiple passes is exact for building the initial count table (external sort or hash partition), which is useful for the unique-sequence table in D.

### D. Pre-tokenized and weighted unique-sequence representation (HF and SentencePiece style)

- Training operates on a table of unique pre-tokens with integer counts, not on the raw corpus. Pair counts are sum over unique pre-tokens of pairs times count. This is exact with respect to the pre-tokenized objective, and memory scales with unique pre-tokens, not bytes. The HF trainer is built this way: a HashMap of words to counts, pair counts, positions per pair, a heap with stale re-push [R].
- Objective change: your current trainer treats each document as one sequence, so merges can span spaces, punctuation and line breaks. A pre-tokenizer splits documents into units and forbids merges across the split. The resulting vocabulary differs. That is a decision about the tokenizer, not an optimization. For code, terminal output, paths and minified text, a split policy affects fragmentation and the quality metrics in section VII.
- Option within your current semantics: deduplicate whole documents, or fixed chunks. This is exact, but real corpora rarely repeat whole documents, so the gain is small.
- Dagan et al. report that pre-tokenization choices affect compression and downstream results [R: https://arxiv.org/html/2402.01035]; I did not rely on specific numbers from it.
- Memory for a large web or code corpus: unique pre-tokens grow sublinearly with corpus size but with a heavy tail of rare identifiers, paths and hashes. I have no measurement for your data; do not assume it will be small. This is the main uncertainty of D.

### E. Parallel and distributed

- What parallelizes exactly: initial counting of pre-token frequencies and pair counts (map-reduce over shards with deterministic merge by sorted key); applying a merge to disjoint sets of unique words (the HF trainer uses rayon for this [R]).
- What does not: the selection of the next merge is inherently sequential, so 48K sequential decisions are a lower bound on latency.
- Determinism: preserved if reductions are integer sums, if the tie-break is a total order on pair and merged bytes, and if selection happens on one thread after a barrier. Floating-point weights would break this.
- On an i7-10700 (8 cores, 16 threads) the gain is bounded by memory bandwidth and the 8 GB limit. I have not measured it.

### F. Other

- Counting by suffix-array or similar structure: not recommended; no evidence of benefit for byte BPE.
- Sampling a subset to train: changes the objective and is not exact; acceptable only as an explicit experiment with a quality comparison.
- Hierarchical or two-stage training (train on unique pre-tokens, then recount): equivalent to D.
- GPU: not recommended. I see no demonstrated GPU-parallel workload. Merge selection is sequential, and the parallel parts (counting, sorting) are memory-bound and small relative to the cost of building a GPU path on Windows with no assumed MI300X access. No recommendation to pursue it.
- Existing implementations (SentencePiece, rs-bpe, minbpe, tiktoken): using their code or merge rules is excluded by your constraints. I mention them only as sources of design ideas and have not verified them here.

## VI. Quantitative Comparison Matrix

Measured values come from the project's CSV [M] or my run [M-me]. Everything else is my estimate [E]. Assumptions: 8 GB RAM machine, HDD about 120 MB/s, a native implementation of the designs that need one, vocabulary 32K, real text with typical code and prose mix. No design below except the current trainer has been built, so every projected cell is unverified.

| Criterion | Current trainer | A. Compact in-memory | B. Memory-mapped | C. External-memory (per-merge passes) | D. Weighted unique pre-tokens (with A layout) | E. Parallel add-on |
|---|---|---|---|---|---|---|
| Exact equivalence to current semantics | Yes (oracle) [M-me, 86 of 86 adversarial] | Yes [E] | Yes [E] | Yes [E] | No unless the unit is the document; yes for the declared pre-tokenized objective | Yes if integer reductions [E] |
| Determinism | Yes [M] | Yes [E] | Yes [E] | Yes [E] | Yes [E] | Yes if single-threaded selection [E] |
| Memory per input byte | about 600 B [M] | 40 to 60 B [E] | 40 to 60 B virtual, resident set depends on paging [E] | small RAM, large disk | about 8 to 40 B per unique pre-token occurrence-free [E, depends on data] | same as host design |
| Runtime at 100 MiB | about 27 min for 253 merges if it fit in RAM [E, linear]; it does not fit | minutes to tens of minutes [E] | likely hours on HDD [E] | days [E] | seconds to minutes [E] | divides counting phases only |
| Disk I/O | none | none | high, random | very high, sequential passes | low | none |
| 100 MiB feasible on 8 GB | No (about 60 GB [E]) | Yes (about 5 GB [E]) | Yes, slowly | Yes | Yes | n/a |
| 1 GiB feasible | No | No | Marginal | Yes, very slow | Likely, if unique pre-tokens are 10 to 20 percent of tokens [E, unverified] | n/a |
| 10 GiB+ feasible | No | No | No | Not practical | Possibly, with partitioned counting [E] | helps counting |
| Implementation complexity | done | medium | medium | high | medium to high, plus policy decision | medium |
| Windows support | yes | yes | yes, with mapping limits [unverified] | yes | yes | yes |
| AMD relevance | none | none | none | none | none | none |
| Recovery and checkpointing | none | merge prefix plus replay [E] | file-based | natural | merge prefix plus replay | same |
| Compatibility with Mission A/A.2 artifacts | yes | yes | yes | yes | yes if pre-tokenizer hash is added to artifact | yes |

Uncertainty: the largest unknown is the unique pre-token fraction of your real corpus. It is not measured. All D numbers depend on it.

## Vocabulary-size analysis (8K, 16K, 24K, 32K, 40K, 48K)

Merges equal vocabulary minus 259: 7,933; 16,125; 24,317; 32,509; 40,701; 48,893. No measurement exists above 512 vocabulary (253 merges).

| Vocab | Merges | Runtime effect | Heap and occurrence index | Tie determinism | Artifact size [E] |
|---|---|---|---|---|---|
| 8K | 7.9K | Early merges dominate cost, later ones are cheap. 31x the merges of the measured run. Do not extrapolate time linearly. | Current design: heap does not shrink, grows with positions. Lazy design: bounded by distinct pairs. | Counts stay high on large corpora, ties rare early | under 0.5 MB |
| 16K | 16.1K | as above | as above | ties start to appear in the tail on small corpora | about 0.5 to 1 MB |
| 24K | 24.3K | as above | as above | ties common in the last thousands of merges if corpus is under 100 MiB | about 1 MB |
| 32K | 32.5K | as above | as above | as above | about 1 to 1.5 MB |
| 40K | 40.7K | as above | as above | as above | about 1.5 MB |
| 48K | 48.9K | token IDs still fit uint16 (max 65,535) | as above | the tie-break key (merged bytes, then pair) decides many late merges on a small corpus; this makes the vocabulary sensitive to the tie rule, so the rule must be frozen and hashed | about 1.5 to 2 MB |

Training one tokenizer to 48K and truncating the merge list gives the smaller vocabularies exactly, because BPE merges are a prefix-ordered sequence. This is true for the current trainer. It stops being true if different vocabulary sizes use different corpus sampling. Merge-update frequency: total occurrence updates equal the sum over merges of that pair's occurrence count; each merge removes at least one token per application, so total applications are at most the corpus token count minus the final token count. At 48K on real text the final token count is roughly 0.2 to 0.3 of input bytes [E, from your earlier 603,564 tokens per 1,048,576 bytes at 48K on synthetic data, which is not representative]. Do not use that ratio for real corpora.

Benchmark plan stages are in section VIII. No vocabulary size is recommended here; that requires the quality evaluation below.

## Tokenizer quality evaluation (required before vocabulary selection)

Compression on the training set is not enough, since BPE will fit it. Required:

- Held-out compression and BPB on documents from the same domains not used for training, plus a separate held-out set from different sources.
- Domain strata: code, terminal output, HTML/CSS, assembly, security artifacts, scientific text, math, Unicode and mixed scripts, rare identifiers, long paths, minified code, mixed natural-language and code.
- Metrics per stratum: bytes per token, BPB at matched original bytes, tokens per word or identifier, identifier fragmentation (tokens per identifier at percentiles 50, 90, 99), rare-token behavior (fraction of vocabulary with count under a threshold in held-out data), vocabulary utilization (entropy and fraction of tokens used at least once), and the fraction of unreachable merges.
- Correctness: encode/decode byte-exact roundtrip on every stratum, on random bytes, invalid UTF-8, empty input, and 10^6 random strings.
- Always compare at the same corpus and the same merge prefix, so differences come from vocabulary size and policy, not data.
- Compare with and without a pre-tokenization policy as an explicit experiment, since it changes the objective.

## VII. Recommended MINK Architecture

What I would choose, given your constraints:

1. Decide the training-unit semantics first (gate). Candidates: whole-document units (current), or a deterministic, versioned, hashed pre-tokenizer. Evaluate both with the quality metrics above on a few MiB before building anything big. If whole-document semantics is kept, the weighted-table option gives no savings and the trainer must handle raw positions, so 1 GiB is out of reach on 8 GB.
2. Keep the current Python trainer as the oracle only.
3. Build a native trainer (language is your choice; Rust or C++ both run on Windows) with typed arrays, a distinct-pair lazy heap, CSR or arena-based occurrence lists, integer counts, and a frozen tie-break key.
4. Use a weighted unique-unit table if the policy permits it, built by partitioned external counting for corpora above RAM.
5. Checkpoint as merge prefix plus replay; do not persist the heap.
6. Parallelism only for counting and for merge application on disjoint units, with selection on a single thread.
7. No GPU work.

What to avoid:

- Per-merge full-corpus passes on a hard disk.
- Relying on memory mapping to fix a per-position design.
- Floating-point or hashed-iteration-order anywhere in selection.
- SQLite for pair counts.
- Treating synthetic-corpus timing as evidence for real data.
- Changing the objective silently (chunking, pre-tokenization) without recording it in the artifact hash.
- Selecting a vocabulary size from compression on the training set.

## VIII. Mission B.1 Recommendation

Is it the right next mission? Yes, with two changes: it must start with the semantics decision gate, and it must be a comparison, not a build of one preferred design. Proposed name: "Mission B.1: Exact BPE Trainer Architecture Experiment."

### Objective

Determine, by measurement on identical corpora, which trainer layout reaches the largest corpus on the 8 GB Windows machine while producing a merge list identical to the reference for the same semantics.

### Architecture hypothesis

Compact native layout plus lazy distinct-pair heap (A) reaches roughly 100 to 150 MiB for whole-document semantics. A weighted unique-unit table (D) reaches 1 GiB or more only if the corpus has strong repetition under a declared pre-tokenizer. Memory-mapped and external-memory designs are included as controls and expected to lose. These are hypotheses, not findings.

### Designs to compare

1. Current Python trainer (baseline and oracle).
2. Python with only the heap fixed (distinct-pair lazy heap), to isolate the heap's contribution.
3. Native compact in-memory (A).
4. Native with memory-mapped arrays (B).
5. External-memory with partitioned counting and a bounded number of passes (C), prototype only.
6. Weighted unique-unit trainer (D) under two policies: whole document, and one declared pre-tokenizer.
7. Any better design that the experiments suggest.

### Stages

1. Semantics gate: write the formal specification (pair counting, boundaries, overlap, tie-break). Decide the policy set. Record it as an artifact field and hash.
2. Oracle and corpora: freeze the reference. Build corpus generators beyond the current toy generator: Zipfian words with a heavy tail, code-like text with long identifiers, runs and periodic strings, high-entropy bytes, many tiny documents, a few huge documents. Add real caller-provided corpora that contain no historical MICROCORE data.
3. Instrumented baseline: per-structure memory accounting for the current trainer at 1, 4, 16 MiB, including heap size over time.
4. Implement designs 2 and 3; verify equality against the oracle.
5. Implement 4 and 5 as controls; measure disk I/O and page faults.
6. Implement 6; measure the unique-unit ratio on every corpus.
7. Scale test: 16, 64, 256 MiB, then 1 GiB if memory permits, at vocabularies 8K, 16K, 32K, 48K.
8. Quality evaluation of the resulting tokenizers (section above), with and without pre-tokenization.
9. Decision report with the matrix filled with measurements.

### Correctness requirements

- Merge list, vocabulary and tokenizer hash identical to the reference for the same units, on every corpus where the reference completes.
- Where the reference is too slow, compare against a second independent implementation (a deliberately simple full-recount-per-merge version in a different language), on at least 100 random corpora up to 1 MiB and at vocabularies up to 8K.
- Exact decoding: every encoded document decodes to the original bytes.
- Determinism: identical hashes over repeated runs, different thread counts, different document-processing orders where order is not part of the semantics, and with randomized hash seeds.

### Stress tests

Long single-byte runs, two-symbol alphabets, Fibonacci and periodic strings, many empty and one-byte documents, documents ending and starting with the same symbol, ties at every count, a corpus that exhausts pairs before the target vocabulary (must fail closed), counts above 2^32 via weights, a corpus of unique random bytes, and deliberately crafted heap-staleness patterns (many decrements followed by increments).

### Memory targets

Set from the stage 3 measurement, not from my estimates. Starting proposal: at least 10x lower bytes per input byte than the 600 B baseline for design 3; peak working set under 5 GB on the 8 GB machine; and a published curve of resident memory against corpus size with at least four points per design.

### Runtime benchmarks

Each configuration runs in a fresh process, repeated at least three times, with wall time, CPU time, peak working set, bytes read and written, and page-fault counts. Report medians and ranges. Separate initialization time from merge time. Report at identical corpora and vocabulary sizes across designs.

### Failure conditions

- Any mismatch against the oracle.
- Nondeterminism across runs or thread counts.
- Peak memory exceeding the target at the 64 MiB point.
- Untested claims of scaling beyond the largest measured size.
- A design whose result depends on iteration order of a hash map.

### Acceptance criteria

All correctness and determinism tests pass at all measured sizes; the comparison matrix contains measured values for every design and corpus; one design is selected with its limits stated; the semantics policy is recorded in the artifact; quality evaluation results exist for at least two vocabulary sizes. The mission does not select a final vocabulary size.

### Deliverables

Specification document; oracle and independent checker; corpus generators with seeds; implementations of the compared designs; benchmark harness with CSV output committed; per-structure memory report; quality-evaluation report; decision report; updated artifact format with policy fields.

### Risks

- The real corpus may have a low repetition rate, which makes D useless and leaves 100 to 150 MiB as the ceiling on this machine.
- The pre-tokenizer decision may hurt quality on code, paths and minified text.
- Native toolchain setup on Windows and an 8 GB machine may consume time.
- The independent checker may be too slow to cover large sizes, leaving correctness at scale partly unverified.
- Benchmarks on a hard disk are noisy.

## IX. Final Vote

- Mission A.2: CONDITIONALLY COMPLETE.
- Mission B: CONDITIONALLY COMPLETE (as a prototype and oracle; the "PERFORMANCE VALIDATED" label is rejected).
- Current incremental algorithm: correct on everything I tested (86 of 86 adversarial runs, plus the earlier 420+ runs); scalable as a specification, not as an implementation. Not proven correct above vocabulary 512 or above 4 MiB.
- Next mission: yes, Mission B.1, reframed as an experiment with a semantics gate.
- Trainer architecture: HYBRID REDESIGN.

## X. Sources and Evidence

Source-backed facts:

- BPE can be implemented in O(N log M) with a linked list, a heap and per-merge position lists, and deduplicating unique tokens gives a speedup by the ratio of total to unique tokens: [Zouhar et al., ACL Findings 2023](https://aclanthology.org/2023.findings-acl.38.pdf).
- A production trainer keeps unique words with counts, a pair-count table, per-pair word positions, and a heap that re-pushes entries whose stored count is stale; it parallelizes counting and updates: [Hugging Face tokenizers trainer source](https://github.com/huggingface/tokenizers/blob/main/tokenizers/src/models/bpe/trainer.rs).
- Pre-tokenization and tokenizer design choices affect compression and downstream behavior: [Dagan et al.](https://arxiv.org/html/2402.01035).

Project measurements [M]: the committed CSVs under tokenizer/benchmarks/mission_a2 and mission_b, as quoted above. My measurements [M-me]: the tracemalloc run on 256 KiB (Linux, Python 3.14), the 150-corpus adversarial equivalence run, the diff of bpe_train_fast.py. Estimates [E]: every projection to 100 MiB, 1 GiB and 10 GiB, all native-layout byte costs, HDD timing, artifact sizes, and the unique pre-token ratio. Unverified general knowledge: Windows memory-mapping behavior, SentencePiece, rs-bpe, minbpe and tiktoken details. Not inspected: Windows behavior of the locks, the A.2 test bodies, the full test-matrix report, git history (only two commits).
