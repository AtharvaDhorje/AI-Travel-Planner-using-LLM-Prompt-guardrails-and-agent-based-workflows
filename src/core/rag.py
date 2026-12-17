"""
Pure-Python BM25 + TF-IDF cosine in-memory vector RAG (Vercel serverless safe).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Tuple

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "this", "your", "you", "they", "their", "our", "near", "best",
    "top", "how", "what", "when", "where", "who", "can", "all", "one", "more",
}


def chunk_text(text: str, chunk_size: int = 900, chunk_overlap: int = 180) -> List[str]:
    """Split text into overlapping sentence/paragraph-aware chunks."""
    if not text or not text.strip():
        return []
    safe_size = max(200, int(chunk_size))
    safe_overlap = max(0, min(int(chunk_overlap), safe_size // 2))

    normalized = re.sub(r"\r\n?", "\n", text).strip()
    if len(normalized) <= safe_size:
        return [normalized]

    chunks: List[str] = []
    start = 0
    length = len(normalized)
    while start < length:
        end = min(start + safe_size, length)
        if end < length:
            split_at = normalized.rfind("\n\n", start + safe_size // 2, end)
            if split_at == -1:
                split_at = normalized.rfind(". ", start + safe_size // 2, end)
                if split_at != -1:
                    split_at += 1
            if split_at == -1:
                split_at = normalized.rfind(" ", start + safe_size // 2, end)
            if split_at > start:
                end = split_at
        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break
        start = max(end - safe_overlap, start + 1)
    return chunks


def _tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9]{2,}", text.lower())
    return [t for t in tokens if t not in _STOPWORDS]


class InMemoryVectorRAG:
    """Lightweight pure-Python BM25 + TF-IDF Cosine Vector Retriever."""

    def __init__(self) -> None:
        self.docs: List[Dict[str, str]] = []
        self._doc_tokens: List[List[str]] = []
        self._doc_tf: List[Counter] = []
        self._idf: Dict[str, float] = {}
        self._avg_len: float = 1.0

    def fit(self, chunks: List[Dict[str, str]]) -> None:
        self.docs = [c for c in chunks if c.get("text", "").strip()]
        if not self.docs:
            return
        self._doc_tokens = [_tokenize(c["text"]) for c in self.docs]
        self._doc_tf = [Counter(toks) for toks in self._doc_tokens]
        n_docs = len(self.docs)
        self._avg_len = max(1.0, sum(len(t) for t in self._doc_tokens) / n_docs)

        df: Counter = Counter()
        for tf in self._doc_tf:
            for term in tf.keys():
                df[term] += 1
        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def retrieve(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        if not self.docs:
            return []
        q_tokens = _tokenize(query)
        k = max(1, min(int(top_k), len(self.docs)))
        if not q_tokens:
            return [
                {
                    "content": d["text"][:1100],
                    "source_url": d.get("source_url", "unknown"),
                    "score": 0.0,
                }
                for d in self.docs[:k]
            ]

        k1 = 1.5
        b = 0.75
        scored: List[Tuple[float, int]] = []
        q_counts = Counter(q_tokens)

        for idx, tf in enumerate(self._doc_tf):
            dl = max(1, len(self._doc_tokens[idx]))
            bm25 = 0.0
            dot = 0.0
            doc_norm = 0.0
            q_norm = 0.0

            for term, qf in q_counts.items():
                idf = self._idf.get(term, 0.0)
                qw = qf * (idf + 0.1)
                q_norm += qw * qw
                f = tf.get(term, 0)
                if f > 0:
                    bm25 += idf * ((f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / self._avg_len)))
                    dw = (1.0 + math.log(f)) * (idf + 0.1)
                    dot += qw * dw

            for term, f in tf.items():
                idf = self._idf.get(term, 0.0)
                dw = (1.0 + math.log(f)) * (idf + 0.1)
                doc_norm += dw * dw

            cosine = (
                dot / (math.sqrt(q_norm) * math.sqrt(doc_norm))
                if (q_norm > 0 and doc_norm > 0)
                else 0.0
            )
            scored.append((bm25 + 2.0 * cosine, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        out: List[Dict[str, Any]] = []
        seen_prefix = set()
        for score, idx in scored:
            text = self.docs[idx]["text"][:1100]
            sig = text[:120].lower()
            if sig in seen_prefix:
                continue
            seen_prefix.add(sig)
            out.append(
                {
                    "content": text,
                    "source_url": self.docs[idx].get("source_url", "unknown"),
                    "score": round(score, 4),
                }
            )
            if len(out) >= k:
                break
        return out
