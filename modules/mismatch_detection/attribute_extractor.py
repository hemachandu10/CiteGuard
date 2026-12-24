"""Deterministic extraction of 11 scientific attributes from claim/evidence text."""

from __future__ import annotations

import re
from typing import Any


_PERCENT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:%|percent(?:age)?\b)", re.IGNORECASE)
_METRIC_NUM_RE = re.compile(
    r"\b(accuracy|precision|recall|f1(?:-score)?|auc|sensitivity|specificity|mortality|survival(?:\s+rate)?|efficacy|error(?:\s+rate)?|rate|score)\s*(?:of|was|is|=|:|to|at|by)?\s*(\d+(?:\.\d+)?)\s*(%)?",
    re.IGNORECASE,
)
_SAMPLE_SIZE_RE = re.compile(
    r"(?:\bn\s*=\s*([\d,]+)\b|\b([\d,]+)\s*(participants?|patients?|subjects?|images?|samples?|cases?|individuals?|volunteers?|animals?|mice|records?|instances?|examples?)\b)",
    re.IGNORECASE,
)
_DOSAGE_OR_UNIT_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(mg/ml|mg/kg|mg|ug|µg|g/l|ml|mm|cm|kg|folds?|x)\b",
    re.IGNORECASE,
)

_POPULATION_GROUPS = {
    "children": re.compile(r"\b(?:children|pediatric|paediatric|kids|infants?|adolescents?|youth)\b", re.IGNORECASE),
    "adults": re.compile(r"\b(?:adults?|grown[- ]ups?)\b", re.IGNORECASE),
    "elderly": re.compile(r"\b(?:elderly|older\s+adults?|geriatric|seniors?)\b", re.IGNORECASE),
    "women": re.compile(r"\b(?:women|females?|pregnant)\b", re.IGNORECASE),
    "men": re.compile(r"\b(?:men|males?)\b", re.IGNORECASE),
    "animals": re.compile(r"\b(?:mice|mouse|rats?|rodents?|animal\s+models?|in\s+vivo\s+mice)\b", re.IGNORECASE),
    "humans": re.compile(r"\b(?:humans?|clinical\s+patients?|human\s+subjects?)\b", re.IGNORECASE),
    "patients_general": re.compile(r"\b(?:patients?|participants?|subjects?)\b", re.IGNORECASE),
}

_INTERVENTION_RE = re.compile(
    r"\b((?:[Dd]rug|[Tt]reatment|[Tt]herapy|[Vv]accine|[Mm]odel|[Aa]lgorithm|[Mm]ethod|[Ii]ntervention|[Cc]ompound|[Ii]nhibitor)\s+(?:[A-Z][A-Za-z0-9\-]*|\d+[A-Za-z0-9\-]*))\b"
)

_OUTCOME_KEYWORDS = {
    "survival": re.compile(r"\b(?:survival|overall\s+survival|survival\s+rate|life\s+expectancy)\b", re.IGNORECASE),
    "mortality": re.compile(r"\b(?:mortality|death\s+rate|deaths?|fatality)\b", re.IGNORECASE),
    "symptoms": re.compile(r"\b(?:symptoms?|pain|fatigue|discomfort|severity)\b", re.IGNORECASE),
    "accuracy": re.compile(r"\b(?:accuracy|correctness|error\s+rate)\b", re.IGNORECASE),
    "sensitivity": re.compile(r"\b(?:sensitivity|true\s+positive\s+rate|recall)\b", re.IGNORECASE),
    "specificity": re.compile(r"\b(?:specificity|true\s+negative\s+rate)\b", re.IGNORECASE),
    "precision": re.compile(r"\b(?:precision|positive\s+predictive\s+value)\b", re.IGNORECASE),
    "f1": re.compile(r"\b(?:f1(?:[- ]score)?)\b", re.IGNORECASE),
    "auc": re.compile(r"\b(?:auc|auroc|roc[- ]auc)\b", re.IGNORECASE),
    "latency": re.compile(r"\b(?:latency|runtime|speed|inference\s+time)\b", re.IGNORECASE),
    "incidence": re.compile(r"\b(?:incidence|prevalence|risk\s+of|infection\s+rate|hospitalization)\b", re.IGNORECASE),
    "blood_pressure": re.compile(r"\b(?:blood\s+pressure|hypertension)\b", re.IGNORECASE),
    "glucose": re.compile(r"\b(?:glucose|glycemic|blood\s+sugar|hba1c)\b", re.IGNORECASE),
}

_DIRECTION_POS = re.compile(
    r"\b(?:increas(?:es?|ed|ing)|improv(?:es?|ed|ing)|enhanc(?:es?|ed|ing)|boost(?:s|ed|ing)|higher|greater|outperform(?:s|ed|ing)|raised?|elevat(?:es?|ed|ing)|gains?)\b",
    re.IGNORECASE,
)
_DIRECTION_NEG = re.compile(
    r"\b(?:decreas(?:es?|ed|ing)|reduc(?:es?|ed|ing)|lower(?:s|ed|ing)|declin(?:es?|ed|ing)|drop(?:s|ped|ping)|impair(?:s|ed|ing)|worsen(?:s|ed|ing)|degrad(?:es?|ed|ing)|underperform(?:s|ed|ing)|fell|fall(?:s|ing))\b",
    re.IGNORECASE,
)
_DIRECTION_NONE = re.compile(
    r"\b(?:no\s+(?:significant\s+)?(?:effect|difference|change|improvement|benefit|association)|unchanged|similar\s+to|comparable\s+to|neither\s+increased\s+nor\s+decreased)\b",
    re.IGNORECASE,
)

_CAUSAL_STRONG = re.compile(
    r"\b(?:causes?|caused|directly\s+causes?|proves?|proven|determines?|drives?|produces?|induces?|eliminates?|cures?|prevents?)\b",
    re.IGNORECASE,
)
_CAUSAL_WEAK = re.compile(
    r"\b(?:associated\s+with|correlated\s+with|linked\s+to|corresponds?\s+to|co[- ]occurs?\s+with|may\s+contribute|suggests?\s+a\s+link|observational\s+link|relationship\s+between)\b",
    re.IGNORECASE,
)

_TEMPORAL_TAGS = {
    "long_term": re.compile(r"\b(?:long[- ]term|chronic|multi[- ]year|permanent|sustained|5[- ]year|five[- ]year|ten[- ]year|10[- ]year)\b", re.IGNORECASE),
    "short_term": re.compile(r"\b(?:short[- ]term|acute|immediate|transient|temporary|single[- ]day|24[- ]hour|one[- ]week|two[- ]week|short\s+follow[- ]up)\b", re.IGNORECASE),
}

_EXP_CONDITIONS = {
    "real_world": re.compile(r"\b(?:real[- ]world|clinical\s+practice|field\s+test(?:ing)?|deployment|routine\s+care|in\s+the\s+wild|prospective\s+hospital)\b", re.IGNORECASE),
    "laboratory": re.compile(r"\b(?:laboratory|lab[- ]based|controlled\s+setting|in\s+vitro|simulated|synthetic\s+benchmark|curated\s+dataset|bench\s+test)\b", re.IGNORECASE),
    "rct": re.compile(r"\b(?:randomized|randomised|double[- ]blind|placebo[- ]controlled|rct)\b", re.IGNORECASE),
    "observational": re.compile(r"\b(?:observational|retrospective|cohort|cross[- ]sectional|survey)\b", re.IGNORECASE),
}

_SCOPE_BROAD = re.compile(
    r"\b(?:all\s+(?:skin\s+tones?|skin\s+types?|populations?|patients?|age\s+groups?|demographics?|domains?|settings?|datasets?|languages?|species|ethnicities)|universally|generally|always|across\s+all|every\s+(?:group|setting|population|type)|globally|without\s+exception)\b",
    re.IGNORECASE,
)
_SCOPE_NARROW = re.compile(
    r"\b(?:only\s+(?:one|a\s+single|specific|certain|light|dark|fair)|one\s+specific|single\s+(?:center|centre|dataset|skin\s+type|population|cohort|country|hospital)|subset|limited\s+to|restricted\s+to|not\s+evaluated|was\s+not\s+tested|were\s+not\s+evaluated|untested|skin[- ]tone\s+performance\s+(?:was\s+)?not\s+evaluated|subgroup\s+only|narrow)\b",
    re.IGNORECASE,
)

_CONTEXT_QUALIFIER = re.compile(
    r"\b(?:only\s+(?:at|when|if|for|in|under|with)|specific\s+dosage|high[- ]dose|low[- ]dose|conditional\s+on|provided\s+that|except\s+when|unless|preliminary|tentative|small\s+pilot|may\s+vary|does\s+not\s+generalize|in\s+combination\s+with)\b",
    re.IGNORECASE,
)

_NEGATED_EVAL_RE = re.compile(
    r"\b(?:not\s+evaluated|not\s+tested|not\s+measured|not\s+assessed|not\s+reported|not\s+examined|no\s+data\s+on|unavailable|unassessed)\b",
    re.IGNORECASE,
)


def _normalize_number(raw: str) -> float | None:
    try:
        return float(raw.replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def extract_scientific_attributes(text: str) -> dict[str, Any]:
    """Extract structured scientific attributes from a claim or evidence passage."""
    src = re.sub(r"\s+", " ", (text or "")).strip()

    # 1. Numerical values & percentages
    percentages = sorted(
        {
            v
            for m in _PERCENT_RE.finditer(src)
            if (v := _normalize_number(m.group(1))) is not None
        }
    )
    metric_values: dict[str, list[float]] = {}
    for m in _METRIC_NUM_RE.finditer(src):
        metric_name = m.group(1).lower().replace("-score", "").replace(" rate", "")
        val = _normalize_number(m.group(2))
        if val is not None:
            metric_values.setdefault(metric_name, [])
            if val not in metric_values[metric_name]:
                metric_values[metric_name].append(val)
    units = [
        {"value": _normalize_number(m.group(1)), "unit": m.group(2).lower()}
        for m in _DOSAGE_OR_UNIT_RE.finditer(src)
    ]

    # 2. Sample sizes
    sample_sizes: list[dict[str, Any]] = []
    for m in _SAMPLE_SIZE_RE.finditer(src):
        raw_num = m.group(1) or m.group(2)
        val = _normalize_number(raw_num)
        unit = (m.group(3) or "n").lower()
        if val is not None and val >= 1:
            sample_sizes.append({"value": int(val) if val.is_integer() else val, "unit": unit})

    # 3. Population / demographic groups
    populations = [
        name
        for name, pat in _POPULATION_GROUPS.items()
        if pat.search(src)
    ]
    # Remove generic 'patients_general' if a more specific demographic is present.
    if len(populations) > 1 and "patients_general" in populations:
        populations.remove("patients_general")

    # 4. Interventions / treatments / models
    interventions = sorted({m.group(1).strip().lower() for m in _INTERVENTION_RE.finditer(src)})

    # 5. Outcomes / measurements
    outcomes = sorted({name for name, pat in _OUTCOME_KEYWORDS.items() if pat.search(src)})

    # 6. Direction of results
    if _DIRECTION_NONE.search(src):
        direction = "none"
    else:
        pos = bool(_DIRECTION_POS.search(src))
        neg = bool(_DIRECTION_NEG.search(src))
        if pos and not neg:
            direction = "positive"
        elif neg and not pos:
            direction = "negative"
        elif pos and neg:
            direction = "mixed"
        else:
            direction = "unspecified"

    # 7. Causal language strength
    if _CAUSAL_STRONG.search(src):
        causal = "strong_causal"
    elif _CAUSAL_WEAK.search(src):
        causal = "associational"
    else:
        causal = "unspecified"

    # 8. Temporal info
    temporal = sorted({name for name, pat in _TEMPORAL_TAGS.items() if pat.search(src)})

    # 9. Experimental conditions
    conditions = sorted({name for name, pat in _EXP_CONDITIONS.items() if pat.search(src)})

    # 10. Scope / generalization
    broad_hits = [m.group(0).lower() for m in _SCOPE_BROAD.finditer(src)]
    narrow_hits = [m.group(0).lower() for m in _SCOPE_NARROW.finditer(src)]
    if broad_hits and not narrow_hits:
        scope = "broad"
    elif narrow_hits and not broad_hits:
        scope = "narrow_or_untested"
    elif broad_hits and narrow_hits:
        scope = "qualified"
    else:
        scope = "unspecified"

    # 11. Qualifications / missing-context cues
    qualifiers = sorted({m.group(0).lower() for m in _CONTEXT_QUALIFIER.finditer(src)})
    not_evaluated = bool(_NEGATED_EVAL_RE.search(src))

    return {
        "percentages": percentages,
        "metric_values": metric_values,
        "units": units,
        "sample_sizes": sample_sizes,
        "populations": populations,
        "interventions": interventions,
        "outcomes": outcomes,
        "direction": direction,
        "causal_strength": causal,
        "temporal": temporal,
        "experimental_conditions": conditions,
        "scope": scope,
        "scope_broad_phrases": broad_hits,
        "scope_narrow_phrases": narrow_hits,
        "qualifiers": qualifiers,
        "states_not_evaluated": not_evaluated,
    }
