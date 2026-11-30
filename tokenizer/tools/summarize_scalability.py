"""Split raw scalability rows into auditable deliverable CSVs."""
from __future__ import annotations
import argparse, csv
from pathlib import Path


def write(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("input", type=Path); parser.add_argument("--output-dir", type=Path, required=True); args = parser.parse_args()
    rows = list(csv.DictReader(args.input.open(encoding="utf-8"))); encoders = [row for row in rows if row["phase"] in {"encode_warm", "decode"}]; trainers = [row for row in rows if row["phase"] == "train"]
    memory = [{key: row[key] for key in ("run_id", "workload_sha256", "workload_bytes", "candidate", "phase", "vocab_size", "peak_tracemalloc_bytes", "note")} for row in rows]
    write(args.output_dir / "ENCODER_RESULTS.csv", encoders); write(args.output_dir / "TRAINER_RESULTS.csv", trainers); write(args.output_dir / "MEMORY_RESULTS.csv", memory)
    print(f"WROTE encoders={len(encoders)} trainers={len(trainers)} memory={len(memory)}")


if __name__ == "__main__": main()
