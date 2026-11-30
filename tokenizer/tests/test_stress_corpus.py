from __future__ import annotations
import hashlib, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from generate_stress_corpus import generate


def main() -> None:
    hashes = []
    for profile in ("repetitive", "diverse", "longtail", "mixed", "adversarial"):
        left, right = generate(profile, 16_384, 1729), generate(profile, 16_384, 1729)
        assert left == right and len(left) == 16_384
        hashes.append(hashlib.sha256(left).hexdigest())
    assert len(set(hashes)) == 5
    print("PASS deterministic fixed-size synthetic stress profiles with distinct hashes")


if __name__ == "__main__": main()
