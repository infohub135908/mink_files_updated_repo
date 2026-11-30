"""CPU-only contracts for the selected GQA control implementation."""
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gqa_model import GQAConfig, GQATransformer, expected_parameter_count, mink_313m_config, mink_41m_pilot_config


def main():
    pilot = mink_41m_pilot_config("math")
    main_config = mink_313m_config("math")
    assert expected_parameter_count(pilot) == 41_103_872
    assert expected_parameter_count(main_config) == 313_467_904
    assert pilot.query_heads // pilot.kv_heads == 4
    model = GQATransformer(GQAConfig(vocab_size=32, d_model=32, layers=2, query_heads=4, kv_heads=1, ffn_hidden=48, max_context=8))
    for bad in (torch.zeros(2, 3, dtype=torch.float32), torch.full((2, 3), 32, dtype=torch.long), torch.zeros(2, 3, 1, dtype=torch.long)):
        try:
            model(bad)
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError("invalid token contract did not fail")
    # There is deliberately no output-head parameter: F.linear uses embedding.weight.
    assert list(name for name, _ in model.named_parameters()).count("embedding.weight") == 1
    print("PASS GQA pilot/main parameter targets, grouping, token contracts, and tied-output design")


if __name__ == "__main__":
    main()
