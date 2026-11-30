"""Recompute vocabulary parameter implications from MINK's actual GQA formula."""
from __future__ import annotations
import csv, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "mink_final_validation" / "src"))
from gqa_model import GQAConfig, expected_parameter_count


def config(vocab: int, width: int, layers: int, query_heads: int, kv_heads: int, ffn: int, context: int) -> GQAConfig:
    return GQAConfig(vocab_size=vocab, d_model=width, layers=layers, query_heads=query_heads, kv_heads=kv_heads, ffn_hidden=ffn, max_context=context, backend="math")


def main() -> None:
    rows = []
    for vocab in (16_000, 24_000, 32_000, 40_000, 48_000, 64_000):
        target = config(vocab, 1024, 24, 16, 4, 2731, 8192); pilot = config(vocab, 512, 6, 8, 2, 1366, 4096)
        rows.append({"vocab_size": vocab, "main_vocab_parameters": vocab * 1024, "main_total_parameters": expected_parameter_count(target), "main_body_parameters": expected_parameter_count(target) - vocab * 1024, "pilot_vocab_parameters": vocab * 512, "pilot_total_parameters": expected_parameter_count(pilot), "pilot_body_parameters": expected_parameter_count(pilot) - vocab * 512, "main_logits_per_position": vocab, "main_logit_elements_bf16_bytes": vocab * 2})
    output = ROOT / "tokenizer" / "reports" / "VOCABULARY_SWEEP.csv"; output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(f"WROTE {len(rows)} rows to {output}")


if __name__ == "__main__": main()
