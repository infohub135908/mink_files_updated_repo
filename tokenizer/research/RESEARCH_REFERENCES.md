# Research references

- [Sennrich, Haddow, Birch (2016), *Neural Machine Translation of Rare Words with Subword Units*](https://aclanthology.org/P16-1162/) — BPE trade-off between vocabulary size and sequence length.
- [Kudo (2018), *Subword Regularization*](https://aclanthology.org/P18-1007/) — Unigram language-model segmentation.
- [SentencePiece Trainer options](https://github.com/google/sentencepiece/blob/master/doc/options.md) — primary documentation for byte fallback, vocabulary constraints and trainer trade-offs.
- [SentencePiece auto-character coverage guide](https://github.com/google/sentencepiece/blob/master/doc/auto_character_coverage.md) — discusses byte-BPE UTF-8-fragment trade-offs and byte fallback.
- [SentencePiece special-symbol documentation](https://github.com/google/sentencepiece/blob/master/doc/special_symbols.md) — special-token allocation and explicit handling rationale.

These sources informed algorithm study only. MINK imports no SentencePiece, Hugging Face, GPT-Nano, Microcore, pretrained vocabulary, merge table, or tokenizer artifact.
