# Optimization baseline

Recorded before performance edits on 2026-11-29.

- Workspace: `D:\code\mink\tokenizer`; Git baseline `6525212adec0b445d98de0cc8d6225515e35ae61`, branch `main`.
- Preserved reference sources: `bpe.py` SHA-256 `EF8E0FD4B4614F24751569DB61FFBEC667B61B3C5270A2886056C9145D77230C`; `unigram.py` `E49C24835866832EF219343F9AE3F7D673FE84B14118060D19D3D0FB2CCBA0C0`; `hybrid.py` `1C61F922AEAD2C017C6ADC263006A7177E351592FC9235BB4EAFE279E42DC13A`.
- Preserved HBT synthetic artifact: SHA-256 `1555B39CA0A9A51ED6E8B7D0303A68174A086C502E027A47A78E4655B631B3F1`.
- Baseline test commands all passed: `test_algorithms.py`, `test_correctness.py`, `test_determinism.py`.

The original 2,306-byte/512-entry benchmark measured byte-BPE at 51,331 B/s, Unigram at 640,123 B/s, and HBT at 41,387 B/s. These historic files were left unchanged.
