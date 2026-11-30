"""Low-overhead, algorithm-level profiler for native tokenizer implementations."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); from mink_tokenizer.bpe import BYTE_OFFSET, ByteBPETokenizer


def profile_reference_bpe(tokenizer: ByteBPETokenizer, data: bytes) -> dict:
    units = [(BYTE_OFFSET + value, index, index + 1) for index, value in enumerate(data)]; scans = comparisons = allocations = 0; started = time.perf_counter_ns()
    for left, right, result in tokenizer.merges:
        merged = []; index = 0; allocations += 1
        while index < len(units):
            comparisons += 1
            if index + 1 < len(units) and units[index][0] == left and units[index + 1][0] == right:
                merged.append((result, units[index][1], units[index + 1][2])); index += 2
            else: merged.append(units[index]); index += 1
        scans += len(units); units = merged
    elapsed = (time.perf_counter_ns() - started) / 1e9
    return {"algorithm": "reference_bpe_encoder", "input_bytes": len(data), "merge_passes": len(tokenizer.merges), "sequence_scans": scans, "pair_comparisons": comparisons, "output_list_allocations": allocations, "final_tokens": len(units), "seconds": elapsed}


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("tokenizer", type=Path); parser.add_argument("input", type=Path); parser.add_argument("--output", type=Path, required=True); args = parser.parse_args()
    tokenizer = ByteBPETokenizer.from_dict(json.loads(args.tokenizer.read_text(encoding="utf-8"))); result = profile_reference_bpe(tokenizer, args.input.read_bytes()); args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8"); print(json.dumps(result))


if __name__ == "__main__": main()
