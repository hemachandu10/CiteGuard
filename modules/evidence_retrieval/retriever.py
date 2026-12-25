"""Lightweight pure-Python BM25 + TF-IDF hybrid evidence retriever.

Designed for 4 GB RAM laptops without requiring PyTorch/FAISS.
Includes an optional hook for Sentence Transformers + FAISS when explicitly
installed and enabled via CITEGUARD_DENSE_RETRIEVAL=1.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from typing import Any


_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "to", "of", "in", "for", "on",
    "with", "at", "by", "from", "as", "into", "through", "during", "before",
    "after", "that", "this", "these", "those", "it", "its", "and", "or",
    "but", "not", "no", "than", "then", "also", "such", "their", "they",
}


def _light_stem(token: str) -> str:
    """Minimal zero-dependency suffix normalization for scientific retrieval."""
    if len(token) <= 4 or any(ch.isdigit() for ch in token):
        return token
    for suffix in ("ations", "ation", "ising", "izing", "ments", "ment", "ness", "ities", "ity", "ings", "ing", "ions", "ion", "ies", "ers", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            base = token[: -len(suffix)]
            return base + ("y" if suffix == "ies" else "")
    return token


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?%?", (text or "").lower())
    return [
        _light_stem(t)
        for t in tokens
        if (len(t) > 1 or t.isdigit()) and t not in _STOPWORDS
    ]


class EvidenceRetriever:
    """Indexes passage chunks and ranks the most relevant passages per atomic claim."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = list(chunks)
        self.backend = "bm25_tfidf"
        self._doc_tokens: list[list[str]] = [_tokenize(c.get("text", "")) for c in self.chunks]
        self._doc_lens = [len(t) for t in self._doc_tokens]
        self._avg_dl = (sum(self._doc_lens) / len(self._doc_lens)) if self._doc_lens else 1.0
        self._df: Counter[str] = Counter()
        self._tf: list[Counter[str]] = []
        for tokens in self._doc_tokens:
            counts = Counter(tokens)
            self._tf.append(counts)
            for term in counts:
                self._df[term] += 1
        self._n_docs = len(self.chunks)

        # Optional dense backend check (never crashes if heavy deps are missing).
        self._dense_index = None
        self._embed_model = None
        if os.getenv("CITEGUARD_DENSE_RETRIEVAL", "0") == "1" and self.chunks:
            self._try_init_dense()

    def _try_init_dense(self) -> None:
        try:
            import faiss  # type: ignore[import-not-found]
            import numpy as np
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

            model_name = os.getenv("CITEGUARD_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
            model = SentenceTransformer(model_name)
            texts = [c.get("text", "") for c in self.chunks]
            emb = model.encode(texts, normalize_embeddings=True)
            arr = np.asarray(emb, dtype="float32")
            index = faiss.IndexFlatIP(arr.shape[1])
            index.add(arr)
            self._embed_model = model
            self._dense_index = index
            self.backend = f"sentence_transformers_faiss:{model_name}"
        except Exception:
            self._dense_index = None
            self._embed_model = None
            self.backend = "bm25_tfidf"

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        return math.log(1.0 + (self._n_docs - df + 0.5) / (df + 0.5))

    def _bm25_score(self, q_tokens: list[str], doc_idx: int, k1: float = 1.5, b: float = 0.75) -> float:
        tf_map = self._tf[doc_idx]
        dl = self._doc_lens[doc_idx] or 1
        score = 0.0
        for term in set(q_tokens):
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            idf = self._idf(term)
            denom = tf + k1 * (1.0 - b + b * dl / self._avg_dl)
            score += idf * (tf * (k1 + 1.0)) / denom
        return score

    def _tfidf_cosine(self, q_tf: Counter[str], doc_idx: int) -> float:
        d_tf = self._tf[doc_idx]
        if not d_tf or not q_tf:
            return 0.0
        dot = 0.0
        q_norm = 0.0
        d_norm = 0.0
        for term, cnt in q_tf.items():
            w = (1.0 + math.log(cnt)) * self._idf(term)
            q_norm += w * w
            if term in d_tf:
                dw = (1.0 + math.log(d_tf[term])) * self._idf(term)
                dot += w * dw
        for term, cnt in d_tf.items():
            dw = (1.0 + math.log(cnt)) * self._idf(term)
            d_norm += dw * dw
        denom = math.sqrt(q_norm) * math.sqrt(d_norm)
        return (dot / denom) if denom > 0 else 0.0

    def search(self, query: str, *, top_k: int = 5, strategy: str = "hybrid") -> list[dict[str, Any]]:
        """Return top-k ranked evidence passages with retrieval scores & backend tag."""
        if not self.chunks:
            return []
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        if self._dense_index is not None and self._embed_model is not None and strategy != "bm25_only":
            import numpy as np

            q_emb = self._embed_model.encode([query], normalize_embeddings=True)
            scores, indices = self._dense_index.search(
                np.asarray(q_emb, dtype="float32"), min(top_k, len(self.chunks))
            )
            results = []
            for score, idx in zip(scores[0].tolist(), indices[0].tolist()):
                if idx < 0:
                    continue
                item = dict(self.chunks[idx])
                item["retrieval_score"] = round(float(score), 4)
                item["retrieval_backend"] = self.backend
                results.append(item)
            return results

        q_tf = Counter(q_tokens)
        q_bigrams = {
            (q_tokens[j], q_tokens[j + 1])
            for j in range(len(q_tokens) - 1)
        }
        bm25_raw = [self._bm25_score(q_tokens, i) for i in range(self._n_docs)]
        max_bm25 = max(bm25_raw) or 1.0

        scored: list[tuple[float, int]] = []
        for i in range(self._n_docs):
            norm_bm25 = bm25_raw[i] / max_bm25 if max_bm25 > 0 else 0.0
            cos = self._tfidf_cosine(q_tf, i)
            if strategy == "bm25_only":
                combined = norm_bm25
            elif strategy == "tfidf_only":
                combined = cos
            else:
                # Boost exact numeric token overlap (critical for scientific claims)
                # and consecutive bigram overlap (helps long multi-topic webpages).
                q_nums = {t for t in q_tokens if any(ch.isdigit() for ch in t)}
                d_nums = {t for t in self._tf[i] if any(ch.isdigit() for ch in t)}
                num_bonus = 0.1 * (len(q_nums & d_nums) / len(q_nums)) if q_nums else 0.0
                d_toks = self._doc_tokens[i]
                d_bigrams = {
                    (d_toks[j], d_toks[j + 1])
                    for j in range(len(d_toks) - 1)
                }
                bigram_bonus = (
                    0.1 * (len(q_bigrams & d_bigrams) / len(q_bigrams))
                    if q_bigrams
                    else 0.0
                )
                combined = 0.55 * norm_bm25 + 0.45 * cos + num_bonus + bigram_bonus
            if combined > 0.0:
                scored.append((combined, i))

        scored.sort(key=lambda pair: -pair[0])
        results: list[dict[str, Any]] = []
        for score, idx in scored[:top_k]:
            item = dict(self.chunks[idx])
            item["retrieval_score"] = round(min(1.0, score), 4)
            item["retrieval_backend"] = (
                f"bm25_tfidf:{strategy}" if strategy != "hybrid" else "bm25_tfidf"
            )
            results.append(item)
        return results


def retrieve_evidence_for_claim(
    claim_text: str,
    chunks: list[dict[str, Any]],
    *,
    top_k: int = 5,
    strategy: str = "hybrid",
) -> list[dict[str, Any]]:
    """Convenience wrapper to rank chunks for a single atomic claim."""
    return EvidenceRetriever(chunks).search(claim_text, top_k=top_k, strategy=strategy)
