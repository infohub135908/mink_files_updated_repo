"""Load the MINK-authored synthetic fixture corpus only."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

FIXTURE_PATH = Path(__file__).with_name("technical_fixture.jsonl")


def load_fixture_records() -> list[dict[str, str]]:
    return [json.loads(line) for line in FIXTURE_PATH.read_text(encoding="utf-8").splitlines() if line]


def fixture_hash() -> str:
    return hashlib.sha256(FIXTURE_PATH.read_bytes()).hexdigest()


def fixture_documents(repetitions: int = 12) -> list[bytes]:
    return [record["text"].encode("utf-8") for _ in range(repetitions) for record in load_fixture_records()]
