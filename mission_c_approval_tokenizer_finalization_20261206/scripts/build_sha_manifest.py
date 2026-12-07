"""Build final SHA-256 manifest for the entire mission workspace.

Covers all deliverables, scripts, manifests, and evidence files.
"""
from __future__ import annotations

import hashlib
import json
import os

W = r"D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def walk_files(root):
    for dirpath, _dn, fns in os.walk(root):
        for fn in sorted(fns):
            if fn.endswith(".tmp") or fn in ("SHA256_MANIFEST.txt", "SHA256_MANIFEST.json"):
                continue
            p = os.path.join(dirpath, fn)
            rel = os.path.relpath(p, root).replace(os.sep, "/")
            yield rel, p


def main():
    entries = []
    for rel, path in walk_files(W):
        sz = os.path.getsize(path)
        h = sha256_file(path)
        entries.append((rel, h, sz))

    # Sort by path for deterministic output
    entries.sort(key=lambda x: x[0])

    manifest_path = os.path.join(W, "SHA256_MANIFEST.txt")
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# MINK Corpus Approval & Tokenizer Finalization — SHA-256 Manifest\n")
        f.write("# Generated: 2026-12-06\n")
        f.write(f"# Total files: {len(entries)}\n")
        f.write(f"# Total bytes: {sum(e[2] for e in entries)}\n")
        f.write("# Format: sha256  bytes  path\n")
        f.write("#\n")
        for rel, h, sz in entries:
            f.write(f"{h}  {sz}  {rel}\n")

    # Also write JSON version
    json_path = os.path.join(W, "SHA256_MANIFEST.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "schema": "mink_sha256_manifest/1",
            "generated_utc": "2026-12-06T00:00:00Z",
            "workspace": W,
            "total_files": len(entries),
            "total_bytes": sum(e[2] for e in entries),
            "entries": [{"path": rel, "sha256": h, "bytes": sz} for rel, h, sz in entries],
        }, f, indent=2)
        f.write("\n")

    print(json.dumps({
        "files": len(entries),
        "bytes": sum(e[2] for e in entries),
        "manifest": manifest_path,
    }, indent=2))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
