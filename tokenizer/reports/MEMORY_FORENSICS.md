# Memory forensics

The decisive memory driver is the atomic BPE document: Fast BPE creates per-document working arrays and event state. It cannot discard that state until the document is encoded. The full 1 MiB document peaked at 282.2 MB private memory. Reframing the same file as independent documents bounds the active tokenizer state by the selected document size.

Observed peak private memory was 39.3 MB at 4 KiB documents, 43.6 MB at 16 KiB, 61.0 MB at 64 KiB, and 123.5 MB at 256 KiB. The 64 KiB durable shard was 65.7 MB, only 4.7 MB above callback mode while retaining IDs and offsets on disk. The callback itself retained no corpus output.

Output representation matters. For a real 16 KiB document producing 9,324 tokens, the Python list container was 74,648 bytes before counting referenced integers, whereas the `array('H')` payload was 18,648 bytes. The selected on-disk representation is packed little-endian uint16 when the maximum ID fits, otherwise uint32. This is a concrete storage reduction; it does not eliminate the BPE encoder's own temporary per-document structures.
