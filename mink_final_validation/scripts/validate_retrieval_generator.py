"""Execute the dedicated deterministic associative-retrieval integrity checks."""
from __future__ import annotations

import runpy
from pathlib import Path


if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "tests" / "test_retrieval_integrity.py"), run_name="__main__")
