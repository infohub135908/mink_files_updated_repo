"""Generate the release SHA-256 manifest last.

Excludes the manifest itself and the final independent-validator reports, which
are self-referential verification artifacts. Excludes __pycache__, .pyc and .tmp.
"""
from __future__ import annotations

import hashlib
import os

V2 = r"D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206\CORRECTION_RELEASE_V2"
OUT = os.path.join(V2, "SHA256_MANIFEST.txt")
SELF_REFERENTIAL = {
    "SHA256_MANIFEST.txt",
    "finalizer/INDEPENDENT_VALIDATION_REPORT_V2.json",
    "finalizer/INDEPENDENT_VALIDATION_REPORT_V2.md",
}


def sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    rows = []
    for dp, dns, fns in os.walk(V2):
        dns[:] = [d for d in dns if d != "__pycache__"]
        for fn in fns:
            if fn.endswith((".pyc", ".tmp")):
                continue
            p = os.path.join(dp, fn)
            rel = os.path.relpath(p, V2).replace("\\", "/")
            if rel in SELF_REFERENTIAL:
                continue
            rows.append((rel, os.path.getsize(p), sha(p)))
    rows.sort()
    total_bytes = sum(r[1] for r in rows)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("# MINK Correction Release V2 SHA-256 manifest\n")
        f.write("# format: sha256  bytes  relative_path\n")
        f.write(f"# files: {len(rows)}  total_bytes: {total_bytes}\n")
        f.write("# Excludes this manifest and the final independent-validator reports (self-referential).\n")
        for rel, size, h in rows:
            f.write(f"{h}  {size}  {rel}\n")
    print(f"{len(rows)} files, {total_bytes} bytes -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
