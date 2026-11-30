# Streaming correctness audit

The streamed callback results were compared document-by-document against both the reference `ByteBPETokenizer` and direct `FastByteBPETokenizer` encoding. IDs, offsets, and byte reconstruction matched for empty input, one byte, invalid bytes, Unicode and special-token-looking text, and 5,000 random bytes. Existing suites also passed 1,005 BPE encoder differentials, deterministic training, algorithm round trips, and stress-corpus checks.

Persistent output was read back and reconstructed per document. Resume was tested by creating a durable one-document partial prefix, reopening in resume mode, skipping exactly that prefix, and verifying document IDs have neither loss nor duplication. A deliberately truncated IDs file was rejected by checksum validation. Dtype boundaries were tested: max ID 48,000 selects uint16; 65,536 selects uint32; values beyond uint32 are rejected.

Important negative result: arbitrary byte splitting within one BPE document is not reference-equivalent. A learned multi-byte piece encodes differently when its bytes are independently tokenized. The implementation intentionally fails an oversized atomic document rather than silently changing IDs. Therefore “streaming” here is document streaming, not exact arbitrary long-document BPE streaming.
