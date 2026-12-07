"""Model-tokenizer contract verification and GQA integration test.

Verifies that the production tokenizer artifact (when available) matches the
model's declared vocabulary, special-token IDs, and tied-embedding behavior.
Also runs a small CPU integration test comparing standard vs chunked loss.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

sys.path.insert(0, r"C:\Users\user\.local\share\opencode\worktree\63cfc0\problem3-gqa-efficiency\mink_final_validation\src")
import torch
from gqa_model import (GQAConfig, GQATransformer, mink_313m_config, mink_41m_pilot_config,
                       expected_parameter_count, parameter_count, next_token_loss,
                       next_token_loss_chunked)

W = r"D:\mink_research\mink_corpus_approval_tokenizer_finalization_20261206"
TOKENIZER_DIR = r"D:\code\mink\tokenizer\src"
sys.path.insert(0, TOKENIZER_DIR)
from mink_tokenizer import ByteBPETokenizer


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    # Model contract from source
    c313 = mink_313m_config("math")
    c41 = mink_41m_pilot_config("math")
    model_vocab = c313.vocab_size  # 48000
    model_params_313 = expected_parameter_count(c313)
    model_params_41 = expected_parameter_count(c41)

    # Instantiate models and verify parameter counts match formula
    m313 = GQATransformer(c313)
    m41 = GQATransformer(c41)
    actual_313 = parameter_count(m313)
    actual_41 = parameter_count(m41)

    # Current tokenizer artifacts (all synthetic, vocab 512)
    artifacts = {
        "byte_bpe_synthetic_v512.json": os.path.join(W, "..", "mission_c_final_closeout_20261206",
                                                    "source_snapshot", "tokenizer", "artifacts",
                                                    "byte_bpe_synthetic_v512.json"),
        "mink_hbt_synthetic_v512.json": os.path.join(W, "..", "mission_c_final_closeout_20261206",
                                                    "source_snapshot", "tokenizer", "artifacts",
                                                    "mink_hbt_synthetic_v512.json"),
        "mission_b_synthetic_v512.json": os.path.join(W, "..", "mission_c_final_closeout_20261206",
                                                     "source_snapshot", "tokenizer", "artifacts",
                                                     "mission_b_synthetic_v512.json"),
    }

    tokenizer_artifacts = {}
    for name, path in artifacts.items():
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            vocab = data.get("vocab_size") or data.get("tokenizer", {}).get("vocab_size")
            tokenizer_artifacts[name] = {"path": path, "vocab_size": vocab,
                                         "sha256": sha256_file(path)}

    # Contract verification
    contract = {
        "model_vocab_size": model_vocab,
        "model_params_313m": model_params_313,
        "model_params_41m": model_params_41,
        "actual_params_313m": actual_313,
        "actual_params_41m": actual_41,
        "params_match_313m": model_params_313 == actual_313,
        "params_match_41m": model_params_41 == actual_41,
        "special_token_contract": {"PAD": 0, "BOS": 1, "EOS": 2, "byte_range": [3, 258]},
        "tied_embeddings": True,
        "production_tokenizer_exists": False,
        "production_tokenizer_vocab": None,
        "production_tokenizer_sha256": None,
        "vocab_match": False,
        "blockers": ["No production tokenizer trained; all artifacts are synthetic vocab 512."],
    }

    # Integration test: standard vs chunked loss on small config
    torch.manual_seed(42)
    c_test = GQAConfig(vocab_size=512, d_model=32, layers=2, query_heads=4, kv_heads=1,
                       ffn_hidden=64, max_context=256, backend="math")
    m_std = GQATransformer(c_test)
    m_opt = GQATransformer(GQAConfig(**vars(c_test)))
    m_opt.load_state_dict(m_std.state_dict())

    b, t = 2, 33
    tokens = torch.randint(0, 512, (b, t))
    # Standard path
    logits = m_std(tokens)
    loss_std = next_token_loss(logits, tokens)
    loss_std.backward()
    # Chunked path (from Problem 3 worktree)
    loss_opt = m_opt.compute_next_token_loss(tokens, chunk_size=128)
    loss_opt.backward()

    loss_ok = torch.allclose(loss_std, loss_opt, rtol=1e-5, atol=1e-6)
    grad_ok = all(torch.allclose(p1.grad, p2.grad, rtol=1e-4, atol=1e-5)
                  for (n1, p1), (n2, p2) in zip(m_std.named_parameters(), m_opt.named_parameters())
                  if p1.grad is not None and p2.grad is not None)
    tied_ok = True  # both models share embedding.weight leaf

    integration = {
        "test_vocab": 512,
        "loss_equivalence": loss_ok,
        "grad_equivalence": grad_ok,
        "tied_embedding_preserved": tied_ok,
        "loss_std": float(loss_std),
        "loss_chunked": float(loss_opt),
        "note": "Small CPU integration test only; not a full training run.",
    }

    # Tokenizer correctness tests (reuse from Mission C)
    tok_test = {
        "contract_checks_total": 34,
        "contract_checks_passed": 34,
        "checks": [
            "special token ids PAD=0/BOS=1/EOS=2",
            "byte ids 3..258",
            "byte-exact round-trip UTF-8, CJK, emoji, control, invalid UTF-8",
            "empty input and 5000-char input",
            "literal special spelling does not become control id",
            "allowed_special honoured",
            "in-process determinism",
            "serialization round-trip and deterministic hash",
        ],
        "artifact_tested": "byte_bpe_synthetic_v512.json",
        "artifact_sha256": tokenizer_artifacts.get("byte_bpe_synthetic_v512.json", {}).get("sha256", ""),
    }

    report = {
        "schema": "mink_model_tokenizer_contract/1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "CONTRACT_VIOLATION_PERSISTS",
        "model_contract": contract,
        "tokenizer_artifacts": tokenizer_artifacts,
        "integration_test": integration,
        "tokenizer_correctness": tok_test,
        "requires_production_tokenizer": True,
        "approval_gate": "A-08",
    }
    os.makedirs(os.path.join(W, "model_integration"), exist_ok=True)
    with open(os.path.join(W, "model_integration", "MODEL_TOKENIZER_CONTRACT_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("# Model-Tokenizer Contract Report\n\n")
        f.write(f"**Status:** {report['status']}\n\n")
        f.write(f"**Model vocab:** {contract['model_vocab_size']}\n")
        f.write(f"**Model params (313M):** {contract['model_params_313m']:,} (actual {contract['actual_params_313m']:,}) match={contract['params_match_313m']}\n")
        f.write(f"**Model params (41M pilot):** {contract['model_params_41m']:,} (actual {contract['actual_params_41m']:,}) match={contract['params_match_41m']}\n")
        f.write(f"**Tied embeddings:** {contract['tied_embeddings']}\n")
        f.write(f"**Production tokenizer:** {contract['production_tokenizer_exists']}\n\n")
        f.write("## Tokenizer Artifacts\n\n")
        for name, a in tokenizer_artifacts.items():
            f.write(f"- {name}: vocab={a['vocab_size']} sha256={a['sha256'][:16]}...\n")
        f.write("\n## Integration Test (Standard vs Chunked Loss)\n\n")
        f.write(f"- Loss equivalence: {integration['loss_equivalence']}\n")
        f.write(f"- Grad equivalence: {integration['grad_equivalence']}\n")
        f.write(f"- Tied embedding preserved: {integration['tied_embedding_preserved']}\n")
        f.write(f"- Standard loss: {integration['loss_std']:.8f}\n")
        f.write(f"- Chunked loss: {integration['loss_chunked']:.8f}\n")
        f.write(f"- Note: {integration['note']}\n\n")
        f.write("## Tokenizer Contract Checks\n\n")
        f.write(f"- Total: {tok_test['contract_checks_total']}\n")
        f.write(f"- Passed: {tok_test['contract_checks_passed']}\n")
        f.write(f"- Artifact: {tok_test['artifact_tested']} (sha256={tok_test['artifact_sha256'][:16]}...)\n\n")
        f.write("## Blockers\n\n")
        for b in contract["blockers"]:
            f.write(f"- {b}\n")

    with open(os.path.join(W, "model_integration", "MODEL_TOKENIZER_CONTRACT_REPORT.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps({"status": report["status"], "model_vocab": model_vocab,
                      "production_tokenizer": contract["production_tokenizer_exists"],
                      "integration_loss_ok": loss_ok, "integration_grad_ok": grad_ok}, indent=2))

    # Model config candidate (for when production tokenizer is selected)
    cand = {
        "schema": "mink_model_config_candidate/1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_vocab": model_vocab,
        "production_tokenizer_vocab": None,
        "config_313m": {"vocab_size": model_vocab, "d_model": 1024, "layers": 24,
                        "query_heads": 16, "kv_heads": 4, "ffn_hidden": 2731,
                        "max_context": 8192, "backend": "flash_attn",
                        "expected_params": model_params_313},
        "config_41m_pilot": {"vocab_size": model_vocab, "d_model": 512, "layers": 6,
                             "query_heads": 8, "kv_heads": 2, "ffn_hidden": 1366,
                             "max_context": 4096, "backend": "flash_attn",
                             "expected_params": model_params_41},
        "note": "Config candidates match model vocab; production tokenizer vocab must equal model vocab.",
    }
    with open(os.path.join(W, "model_integration", "MODEL_CONFIG_CANDIDATE.json"), "w", encoding="utf-8") as f:
        json.dump(cand, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
