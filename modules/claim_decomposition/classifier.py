"""Post-decomposition individual atomic claim classification.

Implements the PPT methodology:
- CITED_FACTUAL: Atomic factual claim linked to >=1 citation marker.
- UNCITED_FACTUAL: Atomic factual claim with no citation marker.
- NON_FACTUAL: Opinion, intention, transition, paper-structure statement, or
  administrative/metadata text — excluded from retrieval & verification.
- CLASSIFICATION_UNCERTAIN: Ambiguous case preserved for human review.
"""

from __future__ import annotations

import json
import re
from enum import Enum
from typing import Any


class ClaimClass(str, Enum):
    CITED_FACTUAL = "CITED_FACTUAL"
    UNCITED_FACTUAL = "UNCITED_FACTUAL"
    NON_FACTUAL = "NON_FACTUAL"
    CLASSIFICATION_UNCERTAIN = "CLASSIFICATION_UNCERTAIN"


_OPINION_PATTERNS = [
    re.compile(r"(?i)\b(?:we|authors?)\s+(?:believe|think|feel|argue\s+that\s+it\s+is\s+best|hope|prefer|recommend\s+considering|encourage)\b"),
    re.compile(r"(?i)\bin\s+(?:our|my)\s+(?:opinion|view|perspective)\b"),
    re.compile(r"(?i)\b(?:is|are|remains?)\s+(?:fascinating|exciting|remarkable|unfortunate|disappointing|elegant|interesting|the\s+most\s+promising|the\s+best\s+approach)\b"),
]

_INTENTION_STRUCTURE_PATTERNS = [
    re.compile(r"(?i)^arxiv:\d{4}\.\d{4,5}(?:v\d+)?\b"),
    re.compile(r"(?i)^(?:in\s+this\s+(?:paper|study|work|section|article)|this\s+(?:paper|study|section|article)\s+(?:is\s+organized|presents|explores|outlines|reviews|discusses|aims|seeks|focuses|describes|introduces))"),
    re.compile(r"(?i)^(?:the\s+remainder\s+of\s+this\s+(?:paper|article)|section\s+\d+(?:\.\d+)*\s+(?:presents|describes|discusses|covers|reviews|introduces|concludes))"),
    re.compile(r"(?i)^(?:in\s+future\s+work|future\s+(?:work|research|studies)\s+(?:will|should|could|may)\s+)"),
    re.compile(r"(?i)^(?:we\s+(?:will|plan\s+to|aim\s+to|intend\s+to|seek\s+to|focus\s+on|propose\s+to\s+explore|outline|benchmark|evaluate|assemble|introduce|present|propose|make\s+(?:the\s+following|\d+|two|three|four|five)\s+contributions?))\b"),
    re.compile(r"(?i)^(?:our\s+(?:goal|aim|objective|contribution|approach)\s+(?:is|in\s+this\s+(?:paper|work)\s+is)\b)"),
    re.compile(r"(?i)^(?:finally|firstly|secondly|thirdly|next|to\s+summarize|in\s+summary|in\s+conclusion|overall|taken\s+together|furthermore|moreover|additionally|however|therefore|thus|consequently),?\s+(?:we\s+(?:turn|move|discuss|examine|consider|outline|present|conclude)|the\s+following\s+section)"),
    re.compile(r"(?i)^(?:figure|table|appendix|section)\s+\d+(?:\.\d+)*\s+(?:shows|illustrates|summarizes|lists|presents|outlines|provides)\b"),
    re.compile(r"(?i)^(?:acknowledg(e)?ments?|funding|conflict\s+of\s+interest|copyright|ethics\s+approval|data\s+availability)\b"),
]

_PURE_TRANSITION_PATTERNS = [
    re.compile(r"(?i)^(?:these\s+(?:issues|questions|challenges)\s+(?:motivate|raise|prompt)\s+(?:our|further)\s+(?:discussion|work|study|questions))\.?$"),
    re.compile(r"(?i)^(?:more\s+research\s+is\s+needed(?:\s+in\s+this\s+area)?)\.?$"),
    re.compile(r"(?i)^(?:let\s+us\s+now\s+(?:consider|discuss|turn\s+to|examine))"),
]

_FACTUAL_CUE_RE = re.compile(
    r"(?i)(?:\d+(?:\.\d+)?\s*%|\bp\s*[<>=]\s*0?\.\d+|\bn\s*=\s*[\d,]+|"
    r"\b\d[\d,]*(?:\.\d+)?\s*(?:mg|ml|kg|mm|cm|patients?|participants?|subjects?|samples?|images?|cases?|deaths?|years?|months?|weeks?|days?|hours?|folds?|x|points?)\b|"
    r"\b(?:achieved|reported|found|demonstrated|showed|observed|revealed|measured|yielded|outperformed|"
    r"increased|decreased|reduced|improved|lowered|raised|elevated|declined|dropped|rose|"
    r"causes?|caused|associated\s+with|correlated\s+with|linked\s+to|leads?\s+to|led\s+to|"
    r"prevents?|treats?|cures?|inhibits?|activates?|enhances?|impairs?|doubles?|triples?|"
    r"consists?\s+of|accounts?\s+for|is\s+defined\s+as|are\s+caused\s+by|can\s+spread|"
    r"significantly|statistically|survival\s+rate|mortality|efficacy|accuracy|precision|recall|f1|auc|sensitivity|specificity|prevalence|incidence|risk\s+factor)\b)"
)

_CLASSIFY_SYSTEM_PROMPT = """You classify individual atomic scientific claims for CiteGuard.
Return ONLY valid JSON:
{"items":[{"atomic_claim_id":"...","classification":"CITED_FACTUAL|UNCITED_FACTUAL|NON_FACTUAL|CLASSIFICATION_UNCERTAIN","reason":"..."}]}
Rules:
- If an atomic statement is an opinion, future intention, transition, paper-structure description, or metadata, return NON_FACTUAL.
- If it makes a verifiable factual assertion and has citation markers, return CITED_FACTUAL.
- If it makes a verifiable factual assertion and has NO citation markers, return UNCITED_FACTUAL.
- If uncertain, return CLASSIFICATION_UNCERTAIN rather than silently excluding.
Every input atomic_claim_id must appear exactly once."""


def classify_atomic_claim(claim: dict[str, Any]) -> dict[str, Any]:
    """Deterministically classify one attributed atomic claim."""
    text = re.sub(r"\s+", " ", str(claim.get("atomic_claim_text", ""))).strip()
    markers = claim.get("attributed_citation_markers")
    if markers is None:
        markers = claim.get("original_citation_markers") or []
    has_citation = bool(markers)

    if not text or len(text.split()) < 3:
        return {
            "claim_class": ClaimClass.NON_FACTUAL.value,
            "is_verifiable": False,
            "classification_reason": "Too short or empty to be a factual assertion.",
            "classification_source": "rule_based",
        }

    # Explicit non-factual cues checked first (opinions, intentions, structure).
    for pat in _OPINION_PATTERNS:
        if pat.search(text) and not re.search(r"\d+(?:\.\d+)?\s*%", text):
            return {
                "claim_class": ClaimClass.NON_FACTUAL.value,
                "is_verifiable": False,
                "classification_reason": "Subjective opinion or value judgment.",
                "classification_source": "rule_based",
            }
    for pat in _INTENTION_STRUCTURE_PATTERNS:
        if pat.search(text):
            return {
                "claim_class": ClaimClass.NON_FACTUAL.value,
                "is_verifiable": False,
                "classification_reason": "Paper structure, intention, transition, or administrative statement.",
                "classification_source": "rule_based",
            }
    for pat in _PURE_TRANSITION_PATTERNS:
        if pat.search(text):
            return {
                "claim_class": ClaimClass.NON_FACTUAL.value,
                "is_verifiable": False,
                "classification_reason": "Generic narrative transition statement.",
                "classification_source": "rule_based",
            }

    has_factual_cue = bool(_FACTUAL_CUE_RE.search(text))
    # Citations are a strong cue for cited factual statements unless filtered above.
    if has_citation and (has_factual_cue or len(text.split()) >= 5):
        return {
            "claim_class": ClaimClass.CITED_FACTUAL.value,
            "is_verifiable": True,
            "classification_reason": (
                "Factual assertion with attributed citation marker(s)."
                if has_factual_cue
                else "Cited substantive statement routed for verification."
            ),
            "classification_source": "rule_based",
        }
    if has_factual_cue:
        return {
            "claim_class": ClaimClass.UNCITED_FACTUAL.value,
            "is_verifiable": True,
            "classification_reason": "Factual scientific assertion without an attributed citation.",
            "classification_source": "rule_based",
        }

    # Declarative statements without strong factual or non-factual cues ->
    # flag as CLASSIFICATION_UNCERTAIN rather than silently excluding.
    if len(text.split()) >= 5 and not text.endswith("?"):
        if has_citation:
            return {
                "claim_class": ClaimClass.CITED_FACTUAL.value,
                "is_verifiable": True,
                "classification_reason": "Declarative cited statement routed for verification.",
                "classification_source": "rule_based",
            }
        return {
            "claim_class": ClaimClass.CLASSIFICATION_UNCERTAIN.value,
            "is_verifiable": False,
            "classification_reason": "Declarative statement lacks strong factual or non-factual cues; retained for review.",
            "classification_source": "rule_based",
        }

    return {
        "claim_class": ClaimClass.NON_FACTUAL.value,
        "is_verifiable": False,
        "classification_reason": "No verifiable factual assertion detected.",
        "classification_source": "rule_based",
    }


def classify_atomic_claims(
    atomic_claims: list[dict[str, Any]],
    *,
    llm: Any | None = None,
    use_llm_for_uncertain: bool = True,
    batch_size: int = 10,
) -> list[dict[str, Any]]:
    """Classify every atomic claim individually. Optionally resolve uncertain ones via LLM."""
    classified: list[dict[str, Any]] = []
    uncertain_indices: list[int] = []

    for idx, claim in enumerate(atomic_claims):
        record = dict(claim)
        info = classify_atomic_claim(record)
        record.update(info)
        classified.append(record)
        if info["claim_class"] == ClaimClass.CLASSIFICATION_UNCERTAIN.value:
            uncertain_indices.append(idx)

    if llm is not None and use_llm_for_uncertain and uncertain_indices:
        valid = {c.value for c in ClaimClass}
        for start in range(0, len(uncertain_indices), max(1, batch_size)):
            chunk_indices = uncertain_indices[start : start + max(1, batch_size)]
            payload = [
                {
                    "atomic_claim_id": classified[i].get("atomic_claim_id"),
                    "text": classified[i].get("atomic_claim_text"),
                    "has_citation": bool(
                        classified[i].get("attributed_citation_markers")
                        or classified[i].get("original_citation_markers")
                    ),
                }
                for i in chunk_indices
            ]
            try:
                resp = llm.generate_json(
                    _CLASSIFY_SYSTEM_PROMPT,
                    "Classify these atomic claims: " + json.dumps({"claims": payload}, ensure_ascii=False),
                )
                items = resp.get("items") if isinstance(resp, dict) else None
                if not isinstance(items, list):
                    continue
                by_id = {
                    str(item.get("atomic_claim_id")): item
                    for item in items
                    if isinstance(item, dict)
                }
                for i in chunk_indices:
                    cid = str(classified[i].get("atomic_claim_id"))
                    match = by_id.get(cid)
                    if not match:
                        continue
                    label = str(match.get("classification", "")).strip().upper()
                    if label not in valid:
                        continue
                    classified[i]["claim_class"] = label
                    classified[i]["is_verifiable"] = label in (
                        ClaimClass.CITED_FACTUAL.value,
                        ClaimClass.UNCITED_FACTUAL.value,
                    )
                    classified[i]["classification_reason"] = str(
                        match.get("reason", classified[i]["classification_reason"])
                    ).strip()
                    classified[i]["classification_source"] = "llm_assisted"
            except Exception:
                # Keep CLASSIFICATION_UNCERTAIN safely on provider failure.
                continue

    return classified
