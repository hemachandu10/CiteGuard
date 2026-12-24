"""Modular NLI interface with honest backend reporting.

Default backend: 'lexical_heuristic_nli' (lightweight, deterministic, 0 MB download).
Optional backend: HuggingFace Transformers NLI enabled ONLY when
CITEGUARD_NLI_ENABLED=1 and torch+transformers are installed.
Never claims to be a neural NLI model when running the heuristic backend.
"""

from __future__ import annotations

import os
import re
from typing import Any

from modules.mismatch_detection.taxonomy import AtomicVerdict


_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "by", "from", "with", "as", "and",
    "or", "but", "that", "this", "these", "those", "it", "its", "they", "their",
    "which", "who", "was", "were", "has", "have", "had", "may", "might", "can",
}

_NEGATION_RE = re.compile(r"\b(?:no|not|never|none|neither|without|failed\s+to|did\s+not|does\s+not|cannot|unable\s+to)\b", re.IGNORECASE)


def _tokens(text: str) -> set[str]:
    return {
        t
        for t in re.findall(r"[a-z0-9%]+", (text or "").lower())
        if len(t) > 1 and t not in _STOPWORDS
    }


def _lexical_nli(claim: str, evidence: str) -> dict[str, Any]:
    """Transparent lexical + negation + attribute-aware NLI heuristic."""
    c_toks = _tokens(claim)
    e_toks = _tokens(evidence)
    if not c_toks or not e_toks:
        return {
            "label": "NEUTRAL",
            "verdict": AtomicVerdict.INSUFFICIENT_EVIDENCE.value,
            "confidence": 0.0,
            "backend": "lexical_heuristic_nli",
            "explanation": "Insufficient overlapping content tokens.",
        }

    overlap_ratio = len(c_toks & e_toks) / max(1, len(c_toks))
    c_neg = bool(_NEGATION_RE.search(claim))
    e_neg = bool(_NEGATION_RE.search(evidence))

    # Check contradiction via explicit negation flip on high-overlap text.
    if overlap_ratio >= 0.45 and (c_neg != e_neg) and not re.search(r"not\s+evaluated", evidence, re.IGNORECASE):
        return {
            "label": "CONTRADICTION",
            "verdict": AtomicVerdict.CONTRADICTED.value,
            "confidence": round(min(0.85, 0.5 + 0.35 * overlap_ratio), 4),
            "backend": "lexical_heuristic_nli",
            "explanation": "Claim and evidence share high lexical overlap with opposite polarity/negation.",
        }

    # Purely lexical baseline signal (kept separate from scientific attribute
    # alignment so ablations compare NLI-only vs attribute-aligned CiteGuard fairly).
    if overlap_ratio >= 0.72 and c_neg == e_neg:
        return {
            "label": "ENTAILMENT",
            "verdict": AtomicVerdict.SUPPORTED.value,
            "confidence": round(min(0.85, 0.4 + 0.45 * overlap_ratio), 4),
            "backend": "lexical_heuristic_nli",
            "explanation": "High lexical overlap with consistent polarity.",
        }

    return {
        "label": "NEUTRAL",
        "verdict": AtomicVerdict.INSUFFICIENT_EVIDENCE.value,
        "confidence": round(max(0.2, 1.0 - overlap_ratio) * 0.6, 4),
        "backend": "lexical_heuristic_nli",
        "explanation": "Evidence does not provide sufficient lexical entailment or negation-based contradiction signal.",
    }


class NLIAdapter:
    """Optional Transformers NLI with automatic fallback to lexical heuristic."""

    def __init__(self, *, enable_transformers: bool | None = None) -> None:
        env_flag = os.getenv("CITEGUARD_NLI_ENABLED", "0") == "1"
        self._wants_neural = env_flag if enable_transformers is None else enable_transformers
        self._model = None
        self._tokenizer = None
        self.backend = "lexical_heuristic_nli"
        if self._wants_neural:
            self._try_load()

    def _try_load(self) -> None:
        try:
            import torch  # noqa: F401  # type: ignore[import-not-found]
            from transformers import (  # type: ignore[import-not-found]
                AutoModelForSequenceClassification,
                AutoTokenizer,
            )

            model_name = os.getenv(
                "CITEGUARD_NLI_MODEL",
                "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
            )
            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self._model.eval()
            self.backend = f"transformers_nli:{model_name}"
        except Exception:
            self._model = None
            self._tokenizer = None
            self.backend = "lexical_heuristic_nli"

    def predict(self, claim: str, evidence: str) -> dict[str, Any]:
        if self._model is None or self._tokenizer is None:
            return _lexical_nli(claim, evidence)

        import torch  # type: ignore[import-not-found]

        inputs = self._tokenizer(
            evidence,
            claim,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        with torch.no_grad():
            logits = self._model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
        id2label = self._model.config.id2label
        best_idx = max(range(len(probs)), key=lambda i: probs[i])
        raw_label = str(id2label[best_idx]).upper()
        conf = round(float(probs[best_idx]), 4)

        if "ENTAIL" in raw_label:
            return {
                "label": "ENTAILMENT",
                "verdict": AtomicVerdict.SUPPORTED.value,
                "confidence": conf,
                "backend": self.backend,
                "explanation": f"Neural NLI predicted ENTAILMENT ({conf:.2f}).",
            }
        if "CONTRADICT" in raw_label:
            return {
                "label": "CONTRADICTION",
                "verdict": AtomicVerdict.CONTRADICTED.value,
                "confidence": conf,
                "backend": self.backend,
                "explanation": f"Neural NLI predicted CONTRADICTION ({conf:.2f}).",
            }
        return {
            "label": "NEUTRAL",
            "verdict": AtomicVerdict.INSUFFICIENT_EVIDENCE.value,
            "confidence": conf,
            "backend": self.backend,
            "explanation": f"Neural NLI predicted NEUTRAL ({conf:.2f}).",
        }


def predict_nli(claim: str, evidence: str) -> dict[str, Any]:
    """Convenience one-shot NLI prediction using the configured default backend."""
    return NLIAdapter().predict(claim, evidence)
