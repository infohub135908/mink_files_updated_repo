"""MINK-HBT: domain-aware, lossless byte-BPE prototype."""
from __future__ import annotations

import re
from .bpe import ByteBPETokenizer


class MINKHBTTokenizer(ByteBPETokenizer):
    """A real variant of BPE: it trains and applies merges inside routed spans.

    This preserves every byte while weighting identifier, path, shell, numeric,
    and configuration-like spans during merge selection. It is a hypothesis, not
    a claim of superiority.
    """

    algorithm = "mink_hbt"
    _patterns = [
        ("path", re.compile(rb"(?:[A-Za-z]:[\\/]|/)[A-Za-z0-9_.~:/\\-]+")),
        ("hex", re.compile(rb"0x[0-9A-Fa-f]+|0b[01]+")),
        ("identifier", re.compile(rb"[A-Za-z_][A-Za-z0-9_]*(?:(?:::|\.)[A-Za-z_][A-Za-z0-9_]*)*")),
        ("number", re.compile(rb"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")),
        ("whitespace", re.compile(rb"[ \t\r\n]+")),
    ]
    DEFAULT_DOMAIN_WEIGHTS = {"general": 1.0, "identifier": 2.0, "path": 2.2, "hex": 1.8, "number": 1.2, "whitespace": 0.8}

    @classmethod
    def _labelled_spans(cls, document: bytes) -> list[tuple[bytes, int, str]]:
        spans: list[tuple[bytes, int, str]] = []
        cursor = 0
        while cursor < len(document):
            candidates = []
            for label, pattern in cls._patterns:
                match = pattern.match(document, cursor)
                if match:
                    candidates.append((-(match.end() - cursor), label, match))
            if candidates:
                _, label, match = min(candidates, key=lambda value: (value[0], value[1]))
                spans.append((match.group(0), cursor, label)); cursor = match.end()
            else:
                end = cursor + 1
                while end < len(document) and not any(pattern.match(document, end) for _, pattern in cls._patterns):
                    end += 1
                spans.append((document[cursor:end], cursor, "general")); cursor = end
        return spans

    @classmethod
    def _training_segments(cls, document: bytes) -> list[tuple[bytes, str]]:
        return [(span, label) for span, _, label in cls._labelled_spans(document)]

    @classmethod
    def train(cls, documents, vocab_size: int, *, domain_weights=None):
        return super().train(documents, vocab_size, domain_weights={**cls.DEFAULT_DOMAIN_WEIGHTS, **(domain_weights or {})})

    def _segments_for_encode(self, data: bytes) -> list[tuple[bytes, int]]:
        return [(span, start) for span, start, _ in self._labelled_spans(data)]
