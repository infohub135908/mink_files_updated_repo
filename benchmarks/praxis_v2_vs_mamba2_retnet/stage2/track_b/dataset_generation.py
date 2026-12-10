"""Stage 2 Track B — Deterministic synthetic language-model dataset.

Builds a small, controlled autoregressive corpus for next-token prediction.
All generation is deterministic given a seed. The corpus is tokenized with the
shared Stage 2 tokenizer (deterministic UTF-8 byte tokenizer, vocab 259:
PAD=0, BOS=1, EOS=2, bytes 3-258).

This is a CONTROLLED sequence-learning benchmark, NOT evidence of general
natural-language intelligence.

Outputs:
  stage2/track_b/dataset_manifest.json   (source, seed, splits, hashes)
  stage2/track_b/raw_results/datasets/*.pt  (tokenized train/val/test tensors)
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

import torch

STAGE2_TRACK_B = os.path.dirname(os.path.abspath(__file__))
STAGE2_COMMON = os.path.join(STAGE2_TRACK_B, "..", "common")
for p in (STAGE2_TRACK_B, STAGE2_COMMON):
    if p not in sys.path:
        sys.path.insert(0, p)

from adapters.tokenizer_adapter import (  # noqa: E402
    DeterministicByteTokenizer, BOS_ID, EOS_ID, PAD_ID, VOCAB_SIZE,
)

VOCAB_SIZE = VOCAB_SIZE  # 259

# ---------------------------------------------------------------------------
# Deterministic synthetic corpus generator
# ---------------------------------------------------------------------------

def make_rng(seed: int):
    import random
    return random.Random(seed)


def generate_sequences(rng, n_sequences: int, max_len: int, motif_vocab: list):
    """Generate synthetic token-ID sequences (already in tokenizer vocab space).

    Structure (motifs are small ints in motif_vocab, mapped to tokenizer byte
    ids via +3 offset to avoid special tokens):
      [BOS] [motif_a] [motif_b] ... [motif_k] [EOS]
    With controlled repetitions and a long-range dependency:
      - A 'key' motif near the start is echoed by a 'query' near the end.
      - Some motifs repeat within the sequence (induction).
    """
    sequences = []
    for _ in range(n_sequences):
        n_motifs = rng.randint(3, max(4, max_len // 2))
        motifs = [rng.choice(motif_vocab) for _ in range(n_motifs)]
        seq = [motifs[0]]  # key motif at start
        # body: mix of repeats and new motifs
        for i in range(1, n_motifs - 1):
            if rng.random() < 0.35 and i > 1:
                seq.append(motifs[rng.randint(0, i)])  # repeat earlier motif (induction)
            else:
                seq.append(rng.choice(motif_vocab))
        # long-range dependency: echo the key motif near the end via a query marker
        seq.append(99)  # query marker (will be remapped)
        seq.append(motifs[0])  # the value to recall
        # trim/pad to <= max_len
        if len(seq) > max_len - 2:  # leave room for BOS/EOS
            seq = seq[: max_len - 2]
        full = [BOS_ID] + [m + 3 for m in seq] + [EOS_ID]
        sequences.append(full)
    return sequences


def tokenize_sequences(sequences, tokenizer: DeterministicByteTokenizer):
    """Sequences are already tokenizer ids; just return as tensors with attention mask."""
    max_len = max(len(s) for s in sequences)
    pad_id = PAD_ID
    input_ids = []
    labels = []
    for s in sequences:
        # input = all but last, labels = all but first (next-token prediction)
        inp = s[:-1]
        lab = s[1:]
        # pad to max_len-1
        L = max_len - 1
        inp = inp + [pad_id] * (L - len(inp))
        lab = lab + [-100] * (L - len(lab))
        input_ids.append(inp)
        labels.append(lab)
    return (
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


def build_corpus(seed: int = 0, n_train: int = 2000, n_val: int = 512,
                 n_test: int = 1024, max_len: int = 48,
                 motif_vocab: Optional[list] = None):
    if motif_vocab is None:
        motif_vocab = list(range(10, 40))  # 30 motifs
    rng = make_rng(seed)
    train_seq = generate_sequences(rng, n_train, max_len, motif_vocab)
    rng2 = make_rng(seed + 1)
    val_seq = generate_sequences(rng2, n_val, max_len, motif_vocab)
    rng3 = make_rng(seed + 2)
    test_seq = generate_sequences(rng3, n_test, max_len, motif_vocab)

    tokenizer = DeterministicByteTokenizer()
    train_ids, train_lab = tokenize_sequences(train_seq, tokenizer)
    val_ids, val_lab = tokenize_sequences(val_seq, tokenizer)
    test_ids, test_lab = tokenize_sequences(test_seq, tokenizer)

    return {
        "train": (train_ids, train_lab),
        "val": (val_ids, val_lab),
        "test": (test_ids, test_lab),
        "tokenizer": tokenizer,
        "max_len": max_len,
        "vocab_size": VOCAB_SIZE,
    }


def save_corpus(corpus: dict, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    torch.save(corpus["train"][0], os.path.join(out_dir, "train_ids.pt"))
    torch.save(corpus["train"][1], os.path.join(out_dir, "train_labels.pt"))
    torch.save(corpus["val"][0], os.path.join(out_dir, "val_ids.pt"))
    torch.save(corpus["val"][1], os.path.join(out_dir, "val_labels.pt"))
    torch.save(corpus["test"][0], os.path.join(out_dir, "test_ids.pt"))
    torch.save(corpus["test"][1], os.path.join(out_dir, "test_labels.pt"))
    tokenizer = corpus["tokenizer"]
    # tokenizer manifest
    tok_manifest = {
        "vocab_size": corpus["vocab_size"],
        "algorithm": "fallback_deterministic_byte",
        "special_tokens": {"<|pad|>": 0, "<|bos|>": 1, "<|eos|>": 2},
        "byte_offset": 3,
        "note": "Benchmark-only fallback tokenizer; NOT the production MINK tokenizer",
    }
    import json as _json
    with open(os.path.join(out_dir, "tokenizer_manifest.json"), "w") as f:
        _json.dump(tok_manifest, f, indent=2)
    tokenizer.save(os.path.join(out_dir, "tokenizer.json"))


def dataset_hash(corpus: dict) -> str:
    h = hashlib.sha256()
    for split in ["train", "val", "test"]:
        ids, lab = corpus[split]
        h.update(ids.numpy().tobytes())
        h.update(lab.numpy().tobytes())
    return h.hexdigest()


__all__ = ["build_corpus", "save_corpus", "dataset_hash", "VOCAB_SIZE",
           "BOS_ID", "EOS_ID", "PAD_ID", "make_rng"]

if __name__ == "__main__":
    corpus = build_corpus(seed=0)
    out_dir = r"D:\mink_files_updated_repo\benchmarks\praxis_v2_vs_mamba2_retnet\stage2\track_b\raw_results\datasets"
    save_corpus(corpus, out_dir)
    manifest = {
        "seed": 0,
        "n_train": len(corpus["train"][0]),
        "n_val": len(corpus["val"][0]),
        "n_test": len(corpus["test"][0]),
        "max_len": corpus["max_len"],
        "vocab_size": corpus["vocab_size"],
        "dataset_hash": dataset_hash(corpus),
        "tokenizer": "fallback_deterministic_byte (benchmark-only, NOT production MINK tokenizer)",
        "generated_at_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
    }
    with open(os.path.join(out_dir, "dataset_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("Saved Track B dataset to", out_dir)
    print("splits: train=%d val=%d test=%d max_len=%d vocab=%d hash=%s" % (
        manifest["n_train"], manifest["n_val"], manifest["n_test"],
        manifest["max_len"], manifest["vocab_size"], manifest["dataset_hash"][:16]))
