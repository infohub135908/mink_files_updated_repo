# Production tokenizer corpus requirements

## Current status: BLOCKED

The fixture corpus is authored solely for algorithm validation. It must not define MINK's production vocabulary.

Before final vocabulary construction, obtain an explicitly approved, legally usable, versioned corpus with manifests, source identity, license/terms review, acquisition hashes, domain/language labels, split policy, and documented deduplication/filtering history. Do not connect Microcore until its separate qualification is complete.

Required balanced coverage: technical English; permissively/licensably sourced code across MINK target languages; shell and PowerShell; systems/configuration files; documentation; database/network/security material; mathematical/scientific notation; paths, commands, logs, identifiers, structured data, Unicode, and long-tail strings. Balance must reflect measured corpus use rather than hard-coded equal quotas.

The production trainer must stream bounded samples deterministically, retain document boundaries, support reproducible weighted sampling and checkpoint/resume, record domain counts and byte counts, audit malformed UTF-8 policy, and emit a signed vocabulary manifest plus tokenizer hash. Exact production token counts are unavailable until the actual tokenizer and approved corpus are joined.
