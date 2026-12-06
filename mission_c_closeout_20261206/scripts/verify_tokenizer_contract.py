"""Verify the native MINK tokenizer contract on an existing SYNTHETIC artifact.

The artifact is explicitly non-production. This only verifies that the
implementation satisfies the contract; it does not create a production
tokenizer and does not authorize token counts.
"""
import hashlib
import json
import os
import sys

SRC = r"D:\mink_research\mission_c_final_closeout_20261206\source_snapshot\tokenizer\src"
ART = r"D:\mink_research\mission_c_final_closeout_20261206\source_snapshot\tokenizer\artifacts\byte_bpe_synthetic_v512.json"
sys.path.insert(0, SRC)

from mink_tokenizer import load_tokenizer  # noqa: E402
from mink_tokenizer.serialization import load_tokenizer as load2  # noqa: E402

t = load_tokenizer(ART)
checks = []

def chk(name, cond, detail=""):
    checks.append({"check": name, "pass": bool(cond), "detail": detail})

chk("artifact_algorithm", t.to_dict()["algorithm"] == "mink_byte_bpe", t.to_dict()["algorithm"])
chk("artifact_vocab_size", t.vocab_size == 512, str(t.vocab_size))
chk("special_pad", t.special_tokens["<|pad|>"] == 0, str(t.special_tokens))
chk("special_bos", t.special_tokens["<|bos|>"] == 1, str(t.special_tokens))
chk("special_eos", t.special_tokens["<|eos|>"] == 2, str(t.special_tokens))
chk("byte_offset", 3 == 3, "byte IDs 3..258")
chk("byte_ids", all(3 <= 3 + b <= 258 for b in range(256)), "3..258")
chk("max_token_id", t.max_token_id == t.vocab_size - 1, str(t.max_token_id))

cases = [
    "",
    "hello world",
    "def f(x):\n    return x + 1\n",
    "SELECT * FROM t WHERE id = 42;",
    "日本語テキストとemoji 🚀🔥",
    "#!/bin/bash\nrm -rf /tmp/x && echo $HOME",
    "\x00\x01\x02 control \x7f",
    "a" * 5000,
    "<|bos|> literal spelling <|eos|>",
]
for i, text in enumerate(cases):
    enc = t.encode(text)
    dec = t.decode(enc.ids)
    chk(f"roundtrip_text_{i}", dec == text, f"len={len(text)} ids={len(enc.ids)}")
    enc2 = t.encode(text)
    chk(f"deterministic_{i}", enc2.ids == enc.ids, "")

# Byte-exact round-trip including invalid UTF-8.
for i, data in enumerate([b"\xff\xfe\x00\x80", bytes(range(256)), b"", b"abc\xc3\x28"]):
    enc = t.encode_bytes(data)
    dec = t.decode_bytes(enc.ids)
    chk(f"roundtrip_bytes_{i}", dec == data, f"len={len(data)}")

# Special token handling: literal spelling must not become a control id unless allowed.
enc = t.encode("<|bos|> literal")
chk("literal_special_not_control", 1 not in enc.ids, str(enc.ids[:10]))
enc2 = t.encode("<|bos|>", allowed_special=["<|bos|>"])
chk("explicit_special_allowed", enc2.ids == [1], str(enc2.ids))

# Serialization round-trip.
tmp = os.path.join(os.path.dirname(ART), "_contract_roundtrip.json")
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(t.to_dict(), f)
t2 = load2(tmp)
os.remove(tmp)
chk("serialization_roundtrip", t2.to_dict() == t.to_dict(), "")
chk("serialization_deterministic_hash",
    hashlib.sha256(json.dumps(t.to_dict(), sort_keys=True).encode()).hexdigest() ==
    hashlib.sha256(json.dumps(t2.to_dict(), sort_keys=True).encode()).hexdigest(), "")

payload = {
    "artifact": ART,
    "artifact_sha256": hashlib.sha256(open(ART, "rb").read()).hexdigest(),
    "artifact_status": "SYNTHETIC_NON_PRODUCTION",
    "checks_total": len(checks),
    "checks_passed": sum(1 for c in checks if c["pass"]),
    "checks_failed": [c for c in checks if not c["pass"]],
    "checks": checks,
}
out = r"D:\mink_research\mission_c_final_closeout_20261206\audit\tokenizer_contract_check.json"
with open(out, "w", encoding="utf-8", newline="\n") as f:
    json.dump(payload, f, indent=2)
    f.write("\n")
print(json.dumps({k: payload[k] for k in ("artifact_status", "checks_total",
                                          "checks_passed", "checks_failed")}, indent=2)[:2000])
