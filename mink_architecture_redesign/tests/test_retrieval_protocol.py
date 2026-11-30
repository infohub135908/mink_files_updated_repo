"""Construct randomized code-like payloads for exact-retrieval evaluation.

This checks task construction, not a trained-model score. The training harness's
delayed-copy task supplies the model-facing randomized-token version.
"""
from pathlib import Path
import random, string


def payloads(seed: int = 9) -> dict[str, str]:
    r=random.Random(seed); ident="".join(r.choice(string.ascii_letters+string.digits+"_") for _ in range(18)); hx="".join(r.choice("0123456789abcdef") for _ in range(32))
    return {"identifier":ident,"path":f"/srv/{ident}/src/{hx[:8]}.rs","function":f"parse_{ident}_{hx[:6]}","number":"".join(r.choice(string.digits) for _ in range(36)),"hex":"0x"+hx,"fragment":f"if ({ident} != 0x{hx[:8]}) {{ return -1; }}","symbols":"<<==::;;"*3,"command":f"git -C /srv/{ident} checkout {hx[:12]}"}


def main() -> None:
    first,second=payloads(9),payloads(10)
    assert set(first)==set(second) and all(first[k]!=second[k] for k in ("identifier","path","function","number","hex","fragment","command"))
    assert all(len(value)>0 for value in first.values())
    print("PASS randomized code-like retrieval payload protocol", first)


if __name__ == "__main__": main()
