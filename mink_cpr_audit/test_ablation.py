"""Run the five required CPR ablations on the same controlled task and seeds."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from train_synthetic import train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--length", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path("ablation_results.csv"))
    args = parser.parse_args()
    rows = []
    for variant in ("full", "no_detail", "no_coarse_update", "no_synthesis", "random_detail"):
        namespace = argparse.Namespace(
            model="cpr", variant=variant, task="copy", length=args.length, levels=3,
            steps=args.steps, batch_size=16, eval_batches=8, vocab=64, lr=3e-3,
            seed=7, threads=1,
        )
        row = train(namespace)
        rows.append(row)
        print(f"{variant}: loss={row['validation_loss']} exact={row['exact_retrieval_accuracy']}")
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
