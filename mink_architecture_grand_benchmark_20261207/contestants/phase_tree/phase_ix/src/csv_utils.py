"""Tiny incremental CSV writer so long CPU experiments flush every completed row."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List


def write_csv_incremental(path: Path, row: Dict[str, object], fieldnames: List[str], reset: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if (reset or not path.exists()) else "a"
    with path.open(mode, newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if mode == "w":
            w.writeheader()
        w.writerow(row)
        f.flush()
