from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "corpus" / "fixtures"))
from fixture_loader import fixture_documents
from mink_tokenizer import ByteBPETokenizer, ByteUnigramTokenizer, MINKHBTTokenizer


def main() -> None:
    docs = fixture_documents(3)
    probe = "namespace::submodule /srv/mink/config.toml 👩🏽‍💻"
    for cls in (ByteBPETokenizer, ByteUnigramTokenizer, MINKHBTTokenizer):
        first, second = cls.train(docs, 340), cls.train(docs, 340)
        assert first.tokenizer_hash() == second.tokenizer_hash()
        assert first.encode(probe).ids == second.encode(probe).ids
        assert [item.ids for item in first.encode_stream([probe, ""])] == [item.ids for item in first.encode_batch([probe, ""])]
    print("PASS reproducible native training, stable IDs, and stream/batch equivalence")


if __name__ == "__main__": main()
