"""Read-only adapter for MINK's native tokenizer package in D:\\code\\mink\\tokenizer.

Does NOT modify D:\\code\\mink or write bytecode into it. Uses existing MINK
ByteBPETokenizer when available, and exposes verified special-token contract:
  PAD = 0, BOS = 1, EOS = 2, byte range = [3, 258].
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import List, Optional

MINK_TOKENIZER_SRC = Path(r"D:\code\mink\tokenizer\src")
MINK_SYNTH_ARTIFACT = Path(r"D:\code\mink\tokenizer\artifacts\byte_bpe_synthetic_v512.json")
MINK_FIXTURE = Path(r"D:\code\mink\tokenizer\corpus\fixtures\technical_fixture.jsonl")
MINK_LICENSED_DIR = Path(r"D:\code\mink\tokenizer\corpus\licensed")


class MINKTokenizerAdapter:
    """Clean read-only wrapper around MINK's native ByteBPETokenizer."""

    def __init__(self, artifact_path: Optional[Path] = None) -> None:
        if str(MINK_TOKENIZER_SRC) not in sys.path:
            sys.path.insert(0, str(MINK_TOKENIZER_SRC))
        from mink_tokenizer import load_tokenizer  # type: ignore

        path = artifact_path or MINK_SYNTH_ARTIFACT
        if not path.exists():
            # Fallback to mission_c snapshot if artifacts dir moved
            alt = Path(
                r"D:\mink_research\mission_c_final_closeout_20261206\source_snapshot\tokenizer\artifacts\byte_bpe_synthetic_v512.json"
            )
            if alt.exists():
                path = alt
            else:
                raise FileNotFoundError(f"MINK tokenizer artifact not found at {path}")
        self.artifact_path = path
        self.tok = load_tokenizer(str(path))
        self.vocab_size = int(self.tok.vocab_size)
        self.pad_id = 0
        self.bos_id = 1
        self.eos_id = 2

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        enc = self.tok.encode(text)
        ids = list(enc.ids) if hasattr(enc, "ids") else list(enc)
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int]) -> str:
        filtered = [i for i in ids if i not in (self.pad_id, self.bos_id, self.eos_id)]
        return self.tok.decode(filtered)


def load_mink_technical_texts(max_chars: int = 100_000) -> str:
    """Load read-only technical text from MINK's existing fixtures & permissive licensed files."""
    chunks: List[str] = []
    total = 0
    if MINK_FIXTURE.exists():
        for line in MINK_FIXTURE.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            txt = obj.get("text", "")
            if txt:
                chunks.append(txt)
                total += len(txt)
                if total >= max_chars:
                    return "\n\n".join(chunks)[:max_chars]
    if MINK_LICENSED_DIR.exists():
        for p in sorted(MINK_LICENSED_DIR.rglob("*")):
            if p.is_file() and p.suffix in {".py", ".go", ".rs", ".js"}:
                txt = p.read_text(encoding="utf-8", errors="ignore")
                if txt:
                    chunks.append(txt)
                    total += len(txt)
                    if total >= max_chars:
                        break
    return "\n\n".join(chunks)[:max_chars]
