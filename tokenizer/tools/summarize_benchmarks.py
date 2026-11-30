"""Create an auditable summary from raw synthetic benchmark rows."""
from __future__ import annotations
import argparse, csv, statistics
from pathlib import Path


def median(values: list[float]) -> float:
    return statistics.median(values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for source in args.inputs:
        for row in csv.DictReader(source.open(encoding="utf-8")):
            groups.setdefault((row["candidate"], row["actual_vocab_size"]), []).append(row)
    summary = []
    for (candidate, vocab), rows in sorted(groups.items(), key=lambda item: (int(item[0][1]), item[0][0])):
        raw_bytes = sum(int(row["raw_bytes"]) for row in rows); tokens = sum(int(row["tokens"]) for row in rows)
        summary.append({"candidate": candidate, "actual_vocab_size": vocab, "fixture_hash": rows[0]["fixture_hash"], "corpus_status": rows[0]["corpus_status"], "raw_bytes": raw_bytes, "tokens": tokens, "tokens_per_byte": tokens / raw_bytes, "bytes_per_token": raw_bytes / tokens, "encode_bytes_per_second_median": median([float(row["encode_bytes_per_second"]) for row in rows]), "decode_bytes_per_second_median": median([float(row["decode_bytes_per_second"]) for row in rows]), "encode_peak_bytes_max": max(int(row["encode_peak_bytes"]) for row in rows), "decode_peak_bytes_max": max(int(row["decode_peak_bytes"]) for row in rows), "training_seconds": rows[0]["training_seconds"], "training_peak_bytes": rows[0]["training_peak_bytes"], "reconstruction": "PASS" if all(row["reconstruction"] == "PASS" for row in rows) else "FAILED"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    print(f"WROTE {len(summary)} summary rows to {args.output}")


if __name__ == "__main__": main()
