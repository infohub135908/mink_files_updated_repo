from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mink_tokenizer import ByteBPETokenizer, MINKHBTTokenizer


def main() -> None:
    bpe = ByteBPETokenizer.train([b"abababab", b"abab"], 262)
    assert b"ab" in bpe.pieces and bpe.vocab_size == 262
    assert bpe.decode_bytes(bpe.encode_bytes(b"abab").ids) == b"abab"
    hbt = MINKHBTTokenizer.train([b"namespace::submodule /srv/mink/runtime config_value"], 300)
    routed = MINKHBTTokenizer._labelled_spans(b"/srv/mink namespace::submodule config_value")
    assert b"".join(span for span, _, _ in routed) == b"/srv/mink namespace::submodule config_value"
    assert {label for _, _, label in routed} >= {"path", "identifier"}
    try: ByteBPETokenizer.train([b"x"], 258)
    except ValueError: pass
    else: raise AssertionError("vocabulary below byte foundation must fail")
    print("PASS deterministic BPE merge, hybrid lossless routing, and vocabulary enforcement")


if __name__ == "__main__": main()
