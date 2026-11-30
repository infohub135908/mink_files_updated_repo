# MINK hybrid validation

## Current verdict

**INSUFFICIENT EVIDENCE — CONTINUE VALIDATION.** The production architecture remains the MINK GQA Transformer control. No KDA, Gated DeltaNet, or hybrid is promoted.

This package begins with the actual workspace audit and separates measured local GQA results from unavailable recurrent/AMD data. It does not substitute an invented Python recurrence for official KDA/GDN.

## What was established

- Existing GQA main/pilot counts are independently verified: 313,467,904 and 41,103,872.
- Existing GQA local causal/copy results are preserved in CSVs.
- AMD Primus documents FLA-validated pure KDA/GDN paths on MI300X, but no MINK custom-hybrid run has occurred.
- FLA and a HIP device are absent locally; fail-closed preflight confirms that no recurrent CPU benchmark was misrepresented.
- Integral DeltaNet remains research-only: its official upstream requirements specify CUDA PyTorch, not ROCm validation.

## Direct answers

1. Fastest actual model: only local GQA has valid MINK model throughput; no recurrent candidate was executed.
2. Speed advantage: unavailable.
3. Lowest validation loss: unavailable; no common corpus exists locally.
4. Strongest associative retrieval: none. GQA’s repaired task reaches only .21875 after 5,000 steps.
5. Best long-range retention: unavailable; GQA copies at length 32 but the serious long-context suite is unrun.
6. Best coding/technical evaluation: unavailable; no held-out corpus/evaluation is present.
7. Best quality-throughput tradeoff: GQA by default only; no fair contender result.
8. Hybrid language-model equivalence: untested.
9. 2K/4K performance survival: untested.
10. MI300X compatibility: upstream pure KDA/GDN paths are documented, custom MINK hybrid is unverified.
11. Evidence to replace MINK GQA: no.

The next authorized step is an approved AMD-host preflight with the pinned upstream FLA/Primus environment, then reference parity and a 41M pilot. It is not a 300M run.
