"""Policy retrieval: heading-aware chunking + BM25, dependency-free.

Swap in an embedding retriever later by keeping the `search()` signature.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .config import settings

TOKEN_RE = re.compile(r"[a-zäöüß0-9]+", re.IGNORECASE)
STOPWORDS = frozenset(
    "a an and are as at be by can do for from how i in is it may my of on or the to what when "
    "with which who will within per their they this that than there do does am".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in (m.lower() for m in TOKEN_RE.findall(text)) if t not in STOPWORDS]


@dataclass(frozen=True)
class Chunk:
    doc: str       # e.g. "Vacation Leave Policy"
    section: str   # e.g. "Carry-over"
    text: str
    source: str    # file name

    @property
    def citation(self) -> str:
        return f"{self.doc} › {self.section}"


def chunk_markdown(path: Path) -> list[Chunk]:
    doc_title, section, buf, chunks = path.stem, "Overview", [], []

    def flush() -> None:
        body = " ".join(buf).strip()
        if body:
            chunks.append(Chunk(doc_title, section, body, path.name))
        buf.clear()

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            doc_title = line[2:].strip()
        elif line.startswith("## "):
            flush()
            section = line[3:].strip()
        elif line.strip():
            buf.append(line.strip())
    flush()
    return chunks


class PolicyIndex:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        # Section titles are indexed too (they are strong signals).
        self.docs = [tokenize(f"{c.doc} {c.section} {c.section} {c.text}") for c in chunks]
        self.tfs = [Counter(d) for d in self.docs]
        self.avgdl = sum(map(len, self.docs)) / max(len(self.docs), 1)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    @classmethod
    def from_dir(cls, policy_dir: Path) -> "PolicyIndex":
        chunks = [c for p in sorted(policy_dir.glob("*.md")) for c in chunk_markdown(p)]
        return cls(chunks)

    def score(self, query_tokens: list[str], i: int) -> float:
        tf, dl, s = self.tfs[i], len(self.docs[i]), 0.0
        for t in query_tokens:
            if t not in tf:
                continue
            f = tf[t]
            s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s

    def search(self, query: str, k: int = 3, min_score: float = 1.0) -> list[tuple[Chunk, float]]:
        q = tokenize(query)
        scored = [(self.chunks[i], self.score(q, i)) for i in range(len(self.chunks))]
        scored = [x for x in scored if x[1] >= min_score]
        return sorted(scored, key=lambda x: x[1], reverse=True)[:k]


@lru_cache(maxsize=1)
def get_index() -> PolicyIndex:
    return PolicyIndex.from_dir(settings.data_dir / "policies")
