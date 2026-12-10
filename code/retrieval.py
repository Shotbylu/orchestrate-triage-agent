"""Lexical retrieval over corpus chunks with BM25.

Why BM25 and not embeddings: the corpus is small (~770 articles), support
questions are keyword-heavy (product names, feature names, error words), and
BM25 is deterministic, offline and debuggable. Vocabulary gaps are handled by
the agent itself, which can rewrite and re-run queries through the search tool.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from corpus import Chunk, Corpus

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be but by can do does for from has have how i if in into is it its "
    "me my of on or our so that the their them then there these they this to was we were "
    "what when where which who why will with you your please hi hello thanks".split()
)


def _stem(token: str) -> str:
    for suffix in ("ing", "ies", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return token


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float
    product_area: str


class BM25Index:
    """Okapi BM25. Title and heading tokens are counted twice so that articles
    whose title matches the question outrank passing mentions in long pages."""

    def __init__(self, corpus: Corpus, k1: float = 1.4, b: float = 0.7):
        self.corpus = corpus
        self.k1, self.b = k1, b
        self._tf: list[Counter[str]] = []
        lengths: list[int] = []
        df: Counter[str] = Counter()
        for chunk in corpus.chunks:
            tokens = tokenize(f"{chunk.title} {chunk.heading}") * 2 + tokenize(chunk.text)
            tf = Counter(tokens)
            self._tf.append(tf)
            lengths.append(len(tokens))
            df.update(tf.keys())
        self._lengths = lengths
        self._avg_len = sum(lengths) / max(len(lengths), 1)
        n = len(lengths)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def _score(self, idx: int, query: list[str]) -> float:
        tf, length = self._tf[idx], self._lengths[idx]
        norm = self.k1 * (1 - self.b + self.b * length / self._avg_len)
        score = 0.0
        for term in query:
            freq = tf.get(term)
            if freq:
                score += self._idf[term] * freq * (self.k1 + 1) / (freq + norm)
        return score

    def search(
        self, query: str, company: str | None = None, top_k: int = 6, per_doc: int = 2
    ) -> list[SearchHit]:
        """Return the best chunks, at most `per_doc` per article, optionally
        restricted to one company. Ties break on chunk id for determinism."""
        terms = tokenize(query)
        if not terms:
            return []
        scored = [
            (self._score(i, terms), chunk.chunk_id, i)
            for i, chunk in enumerate(self.corpus.chunks)
            if company is None or chunk.company == company
        ]
        scored.sort(key=lambda x: (-x[0], x[1]))
        hits: list[SearchHit] = []
        per_doc_count: Counter[str] = Counter()
        for score, _, i in scored:
            if score <= 0 or len(hits) >= top_k:
                break
            chunk = self.corpus.chunks[i]
            if per_doc_count[chunk.doc_id] >= per_doc:
                continue
            per_doc_count[chunk.doc_id] += 1
            doc = self.corpus.documents[chunk.doc_id]
            hits.append(SearchHit(chunk=chunk, score=round(score, 3), product_area=doc.product_area))
        return hits
