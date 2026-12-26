"""Contribution 1: Fine-grained scientific attribute alignment & mismatch detection.

Compares atomic claim attributes directly against evidence attributes:
- Distinguishes CONTRADICTED from INSUFFICIENT_EVIDENCE.
- Never flags simple wording paraphrases as mismatches.
- Produces structured attribute comparison rows and grounded corrections.
"""

from __future__ import annotations

import re
from typing import Any

from modules.mismatch_detection.attribute_extractor import extract_scientific_attributes
from modules.mismatch_detection.taxonomy import AtomicVerdict, MismatchCategory


def _fmt_num(val: float | int) -> str:
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return str(val)


def _sample_unit_group(unit: str) -> str:
    u = unit.lower()
    if u in ("participants", "participant", "patients", "patient", "subjects", "subject", "individuals", "individual", "volunteers", "volunteer", "cases", "case"):
        return "people"
    if u in ("images", "image", "samples", "sample", "records", "record", "examples", "example", "instances", "instance"):
        return "items"
    if u in ("mice", "mouse", "rats", "rat", "animals", "animal"):
        return "animals"
    return u


def _pct_close(a: float, b: float, tol: float = 0.05) -> bool:
    return abs(a - b) <= tol


_INCOMPATIBLE_CONTEXT_CATEGORIES = {
    MismatchCategory.OUTCOME_MISMATCH.value,
    MismatchCategory.EXPERIMENTAL_CONDITION_MISMATCH.value,
    MismatchCategory.POPULATION_MISMATCH.value,
    MismatchCategory.TEMPORAL_MISMATCH.value,
    MismatchCategory.INTERVENTION_MISMATCH.value,
}

_CI_RE = re.compile(
    r"(\d+(?:\.\d+)?%?)\s*CI[:\s]+(\d+(?:\.\d+)?%?)\s*(?:to|[-–])\s*(\d+(?:\.\d+)?%?)",
    re.IGNORECASE,
)

_DURATION_RE = re.compile(
    r"\b(?:over|for|after|within|during)\s+(?:the\s+(?:past|next|first|last)\s+)?(\d+(?:\.\d+)?)\s*(day|week|month|year)s?\b",
    re.IGNORECASE,
)

_CONDITION_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("indoor", "outdoor"),
    ("low-light", "daylight"),
    ("low-light", "bright"),
    ("in vivo", "in vitro"),
    ("synthetic", "real-world"),
    ("controlled", "observational"),
    ("training", "test"),
    ("retrospective", "prospective"),
)


def _extract_cis(text: str) -> list[dict[str, str]]:
    out = []
    for m in _CI_RE.finditer(text or ""):
        out.append({
            "raw": m.group(0),
            "level": m.group(1),
            "low": m.group(2),
            "high": m.group(3),
        })
    return out


def _extract_durations(text: str) -> list[tuple[float, str]]:
    out = []
    for m in _DURATION_RE.finditer(text or ""):
        out.append((float(m.group(1)), m.group(2).lower()))
    return out


def _detect_condition_contrast(claim_text: str, evidence_text: str) -> tuple[str, str] | None:
    cl = (claim_text or "").lower()
    ev = (evidence_text or "").lower()
    for a, b in _CONDITION_CONTRASTS:
        if a in cl and b in ev and a not in ev:
            return (a, b)
        if b in cl and a in ev and b not in ev:
            return (b, a)
    return None


def _build_correction(claim_text: str, comparisons: list[dict[str, Any]]) -> str | None:
    """Suggest a minimal, evidence-grounded correction when exact evidence values exist.

    Safety rule: NEVER generate an automatic numerical replacement when outcome,
    population, intervention, experimental condition, timeframe, or confidence
    interval context is incompatible.
    """
    if any(
        comp.get("status") == "MISMATCH"
        and (
            comp.get("mismatch_category") in _INCOMPATIBLE_CONTEXT_CATEGORIES
            or comp.get("attribute") == "confidence_interval"
        )
        for comp in comparisons
    ):
        return None

    suggested = claim_text
    changed = False

    for comp in comparisons:
        if comp["status"] != "MISMATCH":
            continue
        attr = comp["attribute"]
        c_val = comp.get("claim_value")
        e_val = comp.get("evidence_value")
        if attr == "numerical_value" and isinstance(c_val, str) and isinstance(e_val, str):
            if c_val in suggested:
                suggested = suggested.replace(c_val, e_val, 1)
                changed = True
        elif attr == "sample_size" and isinstance(c_val, str) and isinstance(e_val, str):
            if c_val in suggested:
                suggested = suggested.replace(c_val, e_val, 1)
                changed = True
        elif attr == "causal_strength" and e_val == "associational":
            new_s = re.sub(
                r"\b(?:directly\s+)?causes?\b",
                "is associated with",
                suggested,
                count=1,
                flags=re.IGNORECASE,
            )
            new_s = re.sub(
                r"\bcaused\b",
                "was associated with",
                new_s,
                count=1,
                flags=re.IGNORECASE,
            )
            if new_s != suggested:
                suggested = new_s
                changed = True
        elif attr == "missing_context" and isinstance(e_val, str) and e_val:
            if e_val.lower() not in suggested.lower():
                suggested = suggested.rstrip(". ") + f" ({e_val})."
                changed = True
        elif attr == "direction" and isinstance(e_val, str) and e_val in ("positive", "negative"):
            if e_val == "negative":
                new_s = re.sub(r"\bincreases?\b", "decreases", suggested, count=1, flags=re.IGNORECASE)
                new_s = re.sub(r"\bimprov(?:es?|ed)\b", "worsened", new_s, count=1, flags=re.IGNORECASE)
            else:
                new_s = re.sub(r"\bdecreas(?:es?|ed)\b", "increased", suggested, count=1, flags=re.IGNORECASE)
                new_s = re.sub(r"\breduc(?:es?|ed)\b", "increased", new_s, count=1, flags=re.IGNORECASE)
            if new_s != suggested:
                suggested = new_s
                changed = True

    return suggested if changed else None


def align_scientific_attributes(
    claim_text: str,
    evidence_text: str,
    *,
    claim_attrs: dict[str, Any] | None = None,
    evidence_attrs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare all 11 scientific attributes between an atomic claim and evidence."""
    ca = claim_attrs or extract_scientific_attributes(claim_text)
    ea = evidence_attrs or extract_scientific_attributes(evidence_text)

    comparisons: list[dict[str, Any]] = []
    mismatches: list[str] = []
    contradiction_found = False
    insufficient_found = False
    matched_count = 0

    def _add(
        attribute: str,
        claim_val: Any,
        evid_val: Any,
        status: str,
        category: str | None,
        note: str,
    ) -> None:
        nonlocal contradiction_found, insufficient_found, matched_count
        comparisons.append(
            {
                "attribute": attribute,
                "claim_value": claim_val,
                "evidence_value": evid_val,
                "status": status,
                "mismatch_category": category,
                "note": note,
            }
        )
        if status == "MATCH":
            matched_count += 1
        elif status == "MISMATCH":
            contradiction_found = True
            if category and category not in mismatches:
                mismatches.append(category)
        elif status == "INSUFFICIENT":
            insufficient_found = True
            if category and category not in mismatches:
                mismatches.append(category)

    # 1. Confidence intervals (paired linked measurements — never mix bounds with point estimates!)
    c_cis = _extract_cis(claim_text)
    e_cis = _extract_cis(evidence_text)
    ci_numbers_covered: set[float] = set()
    if c_cis:
        for cci in c_cis:
            for tok in (cci["level"], cci["low"], cci["high"]):
                mnum = re.match(r"(\d+(?:\.\d+)?)", tok)
                if mnum:
                    ci_numbers_covered.add(float(mnum.group(1)))
        if e_cis:
            c0, e0 = c_cis[0], e_cis[0]
            if (c0["level"], c0["low"], c0["high"]) == (e0["level"], e0["low"], e0["high"]):
                _add("confidence_interval", c0["raw"], e0["raw"], "MATCH", None, "Confidence interval matches evidence.")
            else:
                _add(
                    "confidence_interval",
                    c0["raw"],
                    e0["raw"],
                    "MISMATCH",
                    MismatchCategory.NUMERICAL_MISMATCH.value,
                    f"Claim confidence interval ({c0['raw']}) differs from evidence ({e0['raw']}); human review required.",
                )

    # 1b. Explicit duration / observation-period contrast
    c_durs = _extract_durations(claim_text)
    e_durs = _extract_durations(evidence_text)
    if c_durs and e_durs:
        if c_durs[0] != e_durs[0]:
            _add(
                "observation_period",
                f"{_fmt_num(c_durs[0][0])} {c_durs[0][1]}(s)",
                f"{_fmt_num(e_durs[0][0])} {e_durs[0][1]}(s)",
                "MISMATCH",
                MismatchCategory.TEMPORAL_MISMATCH.value,
                f"Observation period differs ({_fmt_num(c_durs[0][0])} {c_durs[0][1]}(s) vs {_fmt_num(e_durs[0][0])} {e_durs[0][1]}(s)).",
            )

    # 1c. Explicit experimental condition contrast (e.g. indoor/low-light vs outdoor/daylight)
    cond_diff = _detect_condition_contrast(claim_text, evidence_text)
    if cond_diff is not None:
        _add(
            "experimental_condition",
            cond_diff[0],
            cond_diff[1],
            "MISMATCH",
            MismatchCategory.EXPERIMENTAL_CONDITION_MISMATCH.value,
            f"Experimental condition differs: claim specifies '{cond_diff[0]}', whereas evidence specifies '{cond_diff[1]}'.",
        )

    # 1d. Numerical values / percentages (skip numbers already verified inside paired CIs)
    c_pcts = ca.get("percentages", [])
    e_pcts = ea.get("percentages", [])
    if c_pcts:
        if e_pcts:
            for cp in c_pcts:
                if cp in ci_numbers_covered:
                    continue
                if any(_pct_close(cp, ep) for ep in e_pcts):
                    _add(
                        "numerical_value",
                        f"{_fmt_num(cp)}%",
                        f"{_fmt_num(cp)}%",
                        "MATCH",
                        None,
                        "Percentage matches the evidence value.",
                    )
                else:
                    closest = min(e_pcts, key=lambda ep: abs(ep - cp))
                    _add(
                        "numerical_value",
                        f"{_fmt_num(cp)}%",
                        f"{_fmt_num(closest)}%",
                        "MISMATCH",
                        MismatchCategory.NUMERICAL_MISMATCH.value,
                        f"Claim reports {_fmt_num(cp)}%, whereas evidence reports {_fmt_num(closest)}%.",
                    )
        else:
            _add(
                "numerical_value",
                ", ".join(f"{_fmt_num(v)}%" for v in c_pcts),
                None,
                "INSUFFICIENT",
                None,
                "Evidence does not report a percentage to verify this numerical claim.",
            )

    # Metric-specific non-percentage numbers (e.g., AUC 0.92 vs 0.85)
    for metric, c_vals in ca.get("metric_values", {}).items():
        if metric in ea.get("metric_values", {}):
            e_vals = ea["metric_values"][metric]
            for cv in c_vals:
                if cv in c_pcts and any(_pct_close(cv, ev) for ev in e_vals):
                    continue
                if any(_pct_close(cv, ev, tol=0.01) for ev in e_vals):
                    continue
                if cv not in c_pcts:
                    closest = min(e_vals, key=lambda ev: abs(ev - cv))
                    _add(
                        f"metric:{metric}",
                        _fmt_num(cv),
                        _fmt_num(closest),
                        "MISMATCH",
                        MismatchCategory.NUMERICAL_MISMATCH.value,
                        f"Claim {metric} is {_fmt_num(cv)}, whereas evidence reports {_fmt_num(closest)}.",
                    )

    # 2. Sample size
    c_samples = ca.get("sample_sizes", [])
    e_samples = ea.get("sample_sizes", [])
    if c_samples:
        if e_samples:
            for cs in c_samples:
                c_grp = _sample_unit_group(cs["unit"])
                same_grp = [es for es in e_samples if _sample_unit_group(es["unit"]) == c_grp]
                pool = same_grp or e_samples
                if any(abs(cs["value"] - es["value"]) == 0 for es in pool):
                    _add(
                        "sample_size",
                        f"{cs['value']:,} {cs['unit']}" if isinstance(cs["value"], int) else f"{cs['value']} {cs['unit']}",
                        f"{cs['value']:,} {cs['unit']}" if isinstance(cs["value"], int) else f"{cs['value']} {cs['unit']}",
                        "MATCH",
                        None,
                        "Sample size matches evidence.",
                    )
                else:
                    closest = min(pool, key=lambda es: abs(es["value"] - cs["value"]))
                    c_str = f"{cs['value']:,}" if isinstance(cs["value"], int) else str(cs["value"])
                    e_str = f"{closest['value']:,}" if isinstance(closest["value"], int) else str(closest["value"])
                    _add(
                        "sample_size",
                        c_str,
                        e_str,
                        "MISMATCH",
                        MismatchCategory.SAMPLE_SIZE_MISMATCH.value,
                        f"Claim cites {c_str} {cs['unit']}, whereas evidence reports {e_str} {closest['unit']}.",
                    )
        else:
            _add(
                "sample_size",
                ", ".join(f"{s['value']} {s['unit']}" for s in c_samples),
                None,
                "INSUFFICIENT",
                None,
                "Evidence does not specify a comparable sample size.",
            )

    # 3. Population / demographic group
    c_pops = set(ca.get("populations", []))
    e_pops = set(ea.get("populations", []))
    if c_pops and e_pops:
        if c_pops & e_pops:
            _add("population", sorted(c_pops), sorted(e_pops), "MATCH", None, "Population group aligns.")
        elif ("patients_general" not in c_pops) and ("patients_general" not in e_pops):
            _add(
                "population",
                sorted(c_pops),
                sorted(e_pops),
                "MISMATCH",
                MismatchCategory.POPULATION_MISMATCH.value,
                f"Claim refers to {sorted(c_pops)}, whereas evidence studied {sorted(e_pops)}.",
            )

    # 4. Intervention / treatment / model
    c_int = set(ca.get("interventions", []))
    e_int = set(ea.get("interventions", []))
    if c_int and e_int:
        if c_int & e_int:
            _add("intervention", sorted(c_int), sorted(e_int), "MATCH", None, "Intervention/model matches.")
        else:
            _add(
                "intervention",
                sorted(c_int),
                sorted(e_int),
                "MISMATCH",
                MismatchCategory.INTERVENTION_MISMATCH.value,
                f"Claim specifies {sorted(c_int)}, whereas evidence evaluates {sorted(e_int)}.",
            )

    # 5. Outcomes / measurements
    c_out = set(ca.get("outcomes", []))
    e_out = set(ea.get("outcomes", []))
    # Remove outcomes that evidence explicitly states were NOT reported/measured.
    e_unreported = {
        o
        for o in e_out
        if re.search(rf"(?i)\b(?:without\s+(?:reporting|measuring|evaluating)|not\s+(?:report|measure|evaluate)\w*|no\s+data\s+on)\s+{re.escape(o.replace('_', ' '))}\b", evidence_text)
    }
    e_out_measured = e_out - e_unreported
    if c_out and (e_out_measured or e_out):
        if c_out & e_out_measured:
            _add("outcome", sorted(c_out), sorted(e_out_measured), "MATCH", None, "Measured outcome aligns.")
        elif e_out_measured:
            _add(
                "outcome",
                sorted(c_out),
                sorted(e_out_measured),
                "MISMATCH",
                MismatchCategory.OUTCOME_MISMATCH.value,
                f"Claim reports outcome {sorted(c_out)}, whereas evidence measured {sorted(e_out_measured)}.",
            )

    # 6. Direction of results
    c_dir = ca.get("direction", "unspecified")
    e_dir = ea.get("direction", "unspecified")
    if c_dir in ("positive", "negative") and e_dir in ("positive", "negative", "none"):
        if c_dir == e_dir:
            _add("direction", c_dir, e_dir, "MATCH", None, "Result direction aligns.")
        else:
            _add(
                "direction",
                c_dir,
                e_dir,
                "MISMATCH",
                MismatchCategory.DIRECTIONAL_MISMATCH.value,
                f"Claim states a {c_dir} direction, whereas evidence indicates {e_dir}.",
            )

    # 7. Causal language strength
    c_caus = ca.get("causal_strength", "unspecified")
    e_caus = ea.get("causal_strength", "unspecified")
    if c_caus == "strong_causal" and e_caus == "associational":
        _add(
            "causal_strength",
            "strong_causal",
            "associational",
            "MISMATCH",
            MismatchCategory.CAUSAL_OVERSTATEMENT.value,
            "Claim uses causal language ('causes/proves'), while evidence reports only association/correlation.",
        )
    elif c_caus != "unspecified" and c_caus == e_caus:
        _add("causal_strength", c_caus, e_caus, "MATCH", None, "Causal strength matches.")

    # 8. Temporal information
    c_temp = set(ca.get("temporal", []))
    e_temp = set(ea.get("temporal", []))
    if c_temp and e_temp:
        if c_temp & e_temp:
            _add("temporal", sorted(c_temp), sorted(e_temp), "MATCH", None, "Temporal scope aligns.")
        else:
            _add(
                "temporal",
                sorted(c_temp),
                sorted(e_temp),
                "MISMATCH",
                MismatchCategory.TEMPORAL_MISMATCH.value,
                f"Claim states {sorted(c_temp)}, whereas evidence reports {sorted(e_temp)}.",
            )

    # 9. Experimental conditions
    c_cond = set(ca.get("experimental_conditions", []))
    e_cond = set(ea.get("experimental_conditions", []))
    if c_cond and e_cond:
        if c_cond & e_cond:
            _add("experimental_condition", sorted(c_cond), sorted(e_cond), "MATCH", None, "Experimental condition matches.")
        else:
            _add(
                "experimental_condition",
                sorted(c_cond),
                sorted(e_cond),
                "MISMATCH",
                MismatchCategory.EXPERIMENTAL_CONDITION_MISMATCH.value,
                f"Claim states {sorted(c_cond)}, whereas evidence used {sorted(e_cond)}.",
            )

    # 10. Scope / generalization
    c_scope = ca.get("scope", "unspecified")
    e_scope = ea.get("scope", "unspecified")
    if c_scope == "broad" and ea.get("states_not_evaluated"):
        _add(
            "scope",
            ", ".join(ca.get("scope_broad_phrases", [])) or "broad",
            "not evaluated in evidence",
            "INSUFFICIENT",
            MismatchCategory.SCOPE_MISMATCH.value,
            "Claim generalizes broadly, while evidence states this scope was not evaluated.",
        )
    elif c_scope == "broad" and e_scope == "narrow_or_untested":
        _add(
            "scope",
            ", ".join(ca.get("scope_broad_phrases", [])) or "broad",
            ", ".join(ea.get("scope_narrow_phrases", [])) or "narrow",
            "MISMATCH",
            MismatchCategory.SCOPE_MISMATCH.value,
            "Claim generalizes broadly, whereas evidence covers only a narrow/specific scope.",
        )
    elif ea.get("states_not_evaluated") and not comparisons:
        _add(
            "scope",
            claim_text[:80],
            "not evaluated",
            "INSUFFICIENT",
            MismatchCategory.SCOPE_MISMATCH.value,
            "Evidence explicitly notes the claimed property was not evaluated.",
        )
    elif c_scope != "unspecified" and c_scope == e_scope:
        _add("scope", c_scope, e_scope, "MATCH", None, "Claim scope aligns with evidence scope.")

    # 11. Missing scientific context / qualifiers
    c_quals = set(ca.get("qualifiers", []))
    e_quals = set(ea.get("qualifiers", []))
    if e_quals and not c_quals:
        qualifier_str = ", ".join(sorted(e_quals))
        _add(
            "missing_context",
            "unqualified claim",
            qualifier_str,
            "MISMATCH",
            MismatchCategory.MISSING_CONTEXT.value,
            f"Claim omits important evidence qualifier(s): {qualifier_str}.",
        )
    elif e_quals and (c_quals & e_quals):
        _add(
            "missing_context",
            ", ".join(sorted(c_quals & e_quals)),
            ", ".join(sorted(c_quals & e_quals)),
            "MATCH",
            None,
            "Necessary scientific qualifier(s) preserved.",
        )

    # Determine suggested verdict from attribute alignment.
    if contradiction_found:
        suggested_verdict = AtomicVerdict.CONTRADICTED.value
    elif insufficient_found and matched_count == 0:
        suggested_verdict = AtomicVerdict.INSUFFICIENT_EVIDENCE.value
    elif matched_count > 0 and not insufficient_found:
        suggested_verdict = AtomicVerdict.SUPPORTED.value
    elif insufficient_found:
        suggested_verdict = AtomicVerdict.INSUFFICIENT_EVIDENCE.value
    else:
        suggested_verdict = AtomicVerdict.INSUFFICIENT_EVIDENCE.value

    correction = _build_correction(claim_text, comparisons) if contradiction_found else None
    total_checked = len(comparisons)
    alignment_score = (
        round(matched_count / total_checked, 4) if total_checked > 0 else 0.0
    )

    return {
        "claim_attributes": ca,
        "evidence_attributes": ea,
        "attribute_comparisons": comparisons,
        "mismatch_categories": mismatches,
        "primary_mismatch": mismatches[0] if mismatches else None,
        "suggested_verdict": suggested_verdict,
        "alignment_score": alignment_score,
        "correction_suggestion": correction,
    }
