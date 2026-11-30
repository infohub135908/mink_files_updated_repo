"""Create deterministic, MINK-authored synthetic tokenizer stress corpora."""
from __future__ import annotations
import argparse, hashlib, json, random
from pathlib import Path

DOMAINS = ("english", "python", "cpp", "rust", "go", "typescript", "shell", "powershell", "sql", "json", "yaml", "html", "assembly", "math", "path", "network", "hex", "unicode", "identifier", "mixed")


def document(domain: str, rng: random.Random, index: int, profile: str) -> str:
    suffix = f"{rng.getrandbits(64):016x}" if profile in {"diverse", "longtail", "adversarial"} else "stable"
    ident = f"mink_{domain}_scheduler_{index % 97}_{suffix}"
    values = {
        "english": f"The {ident} preserves deterministic order while bounded queues prevent unbounded memory growth.\n",
        "python": f"def {ident}(path: str, timeout_ms: int = {index % 9000 + 1}) -> dict[str, object]:\n\treturn {{'path': path, 'id': '{suffix}'}}\n",
        "cpp": f"std::vector<uint8_t> {ident}; if ({ident}.size() > 0) return static_cast<int>({ident}.size());\n",
        "rust": f"pub fn {ident}(bytes: &[u8]) -> u64 {{ bytes.iter().fold(0, |a, b| a ^ u64::from(*b)) }}\n",
        "go": f"func {ident}(addr string) (string, error) {{ return net.LookupHost(addr) }}\n",
        "typescript": f"export async function {ident}<T>(url: string): Promise<T> {{ return (await fetch(url)).json() as T; }}\n",
        "shell": f"PATH=/opt/mink/bin:$PATH; minkctl inspect --id {suffix} --format=json\n",
        "powershell": f"Get-ChildItem -LiteralPath 'C:\\MINK\\{ident}' | Select-Object Name,Length\n",
        "sql": f"SELECT {ident}, COUNT(*) FROM audit_log WHERE created_at >= '2026-01-{index % 28 + 1:02d}' GROUP BY {ident};\n",
        "json": f'{{"id":"{ident}","retry":{index % 8},"hash":"{suffix}","enabled":true}}\n',
        "yaml": f"service: mink\nworker: {ident}\ntimeout_ms: {index % 9000 + 1}\n",
        "html": f"<section data-id=\"{ident}\"><code>{suffix}</code></section>\n",
        "assembly": f"mov rax, qword ptr [rbp-0x{index % 255:02x}]\ncall qword ptr [rax+0x18]\n",
        "math": f"∇L(θ)=Jᵀ(Jθ-y)+λθ; α_{index % 19}=2.0e-{index % 9 + 1}; Σᵢxⁱ\n",
        "path": f"/srv/mink/{ident}/logs/worker-{index % 32}.log C:\\MINK\\{ident}\\config.toml\n",
        "network": f"https://api.example.invalid:{8000 + index % 999}/v1/{ident}?trace={suffix}; [2001:db8::{index % 999}]:443\n",
        "hex": f"0x{suffix}{rng.getrandbits(64):016x} 0b{rng.getrandbits(32):032b} sha256:{suffix}\n",
        "unicode": f"naïve café Ελληνικά العربية हिन्दी 日本語 👩🏽‍💻 {ident} e\u0301\n",
        "identifier": f"very_long_{ident}_with_multiple_semantic_segments::submodule::parseHTTPResponse_v{index % 13}\n",
        "mixed": f"Error E{4000 + index % 800}: {ident}; inspect /etc/mink/{suffix}.toml then run minkctl diagnose --json.\n",
    }
    return values[domain]


def generate(profile: str, target_bytes: int, seed: int) -> bytes:
    rng = random.Random(seed); output = bytearray(); index = 0
    while len(output) < target_bytes:
        if profile == "repetitive": domain = DOMAINS[index % 5]
        elif profile == "diverse": domain = DOMAINS[index % len(DOMAINS)]
        elif profile == "longtail": domain = ("identifier", "path", "network", "hex", "unicode", "mixed")[index % 6]
        elif profile == "adversarial":
            text = ("A" * (64 + index % 512) + "!!!???{}[]()<>" * 8 + f"{rng.getrandbits(128):032x}" + "👩🏽‍💻\n").encode("utf-8"); output.extend(text); index += 1; continue
        else: domain = DOMAINS[(index * 7 + rng.randrange(len(DOMAINS))) % len(DOMAINS)]
        output.extend(document(domain, rng, index, profile).encode("utf-8")); index += 1
    return bytes(output[:target_bytes])


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--profile", choices=("repetitive", "diverse", "longtail", "mixed", "adversarial"), required=True); parser.add_argument("--bytes", type=int, required=True); parser.add_argument("--seed", type=int, default=1729); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); payload = generate(args.profile, args.bytes, args.seed); args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_bytes(payload)
    metadata = {"status": "SYNTHETIC", "profile": args.profile, "seed": args.seed, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(), "domains": list(DOMAINS)}
    args.output.with_suffix(args.output.suffix + ".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8"); print(json.dumps(metadata))


if __name__ == "__main__": main()
