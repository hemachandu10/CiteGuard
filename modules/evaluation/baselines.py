"""Comparable baseline and ablation evaluators run on identical samples."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from modules.claim_decomposition.classifier import classify_atomic_claim
from modules.evaluation.metrics import (
    classification_metrics,
    mismatch_detection_metrics,
    verification_agreement_rate,
)
from modules.evidence_verification.dual_verification import (
    needs_dual_verification,
    run_dual_verification,
)
from modules.evidence_verification.nli_adapter import NLIAdapter
from modules.evidence_verification.verifier import verify_atomic_claim


def load_json_benchmark(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_claim_classification(benchmark_path: Path) -> dict[str, Any]:
    """Evaluate CiteGuard's atomic claim classifier on the 30-item pilot benchmark."""
    data = load_json_benchmark(benchmark_path)
    items = data.get("items", [])
    y_true: list[str] = []
    y_pred: list[str] = []
    details: list[dict[str, Any]] = []
    for item in items:
        pred_info = classify_atomic_claim(
            {
                "atomic_claim_text": item["text"],
                "attributed_citation_markers": item.get("cited_markers", []),
            }
        )
        y_true.append(item["expected_class"])
        y_pred.append(pred_info["claim_class"])
        details.append(
            {
                "id": item["id"],
                "expected": item["expected_class"],
                "predicted": pred_info["claim_class"],
                "correct": item["expected_class"] == pred_info["claim_class"],
                "reason": pred_info["classification_reason"],
            }
        )
    metrics = classification_metrics(
        y_true,
        y_pred,
        labels=["CITED_FACTUAL", "UNCITED_FACTUAL", "NON_FACTUAL", "CLASSIFICATION_UNCERTAIN"],
    )
    return {
        "benchmark_name": data.get("benchmark_name"),
        "is_synthetic": bool(data.get("is_synthetic", True)),
        "metrics": metrics,
        "details": details,
    }


def evaluate_mismatch_benchmark(
    benchmark_path: Path,
    *,
    llm: Any | None = None,
    include_direct_llm_baseline: bool = False,
) -> dict[str, Any]:
    """Compare Retrieval+NLI baseline, CiteGuard (no attribute align), and Full CiteGuard.

    Optionally includes DirectLLMBaseline when an LLM client is explicitly provided.
    All evaluators score the exact same benchmark pairs.
    """
    data = load_json_benchmark(benchmark_path)
    items = data.get("items", [])
    adapter = NLIAdapter()

    systems: dict[str, dict[str, Any]] = {}

    # 1. Baseline: Lexical/NLI only (no explicit attribute alignment)
    y_true_v: list[str] = []
    gold_mm: list[str | None] = []
    nli_preds_v: list[str] = []
    nli_preds_mm: list[list[str]] = []

    # 2. Ablation: CiteGuard without attribute alignment
    no_attr_v: list[str] = []
    no_attr_mm: list[list[str]] = []

    # 3. Full CiteGuard (with attribute alignment, without dual verification)
    no_dual_v: list[str] = []
    no_dual_mm: list[list[str]] = []

    # 4. Full CiteGuard (with attribute alignment + dual verification trigger)
    full_v: list[str] = []
    full_mm: list[list[str]] = []
    p1_for_agree: list[str | None] = []
    p2_for_agree: list[str | None] = []
    full_details: list[dict[str, Any]] = []

    # 5. Optional Direct LLM baseline
    llm_v: list[str] = []
    llm_mm: list[list[str]] = []

    for item in items:
        claim_text = item["modified_claim"]
        evid_text = item["evidence"]
        expected_v = item["expected_verdict"]
        expected_mm = item.get("expected_mismatch_category")

        y_true_v.append(expected_v)
        gold_mm.append(expected_mm)

        passage = [{"text": evid_text, "page_number": 1, "chunk_id": f"{item['example_id']}:C1"}]
        claim_obj = {"atomic_claim_id": item["example_id"], "atomic_claim_text": claim_text}

        # NLI-only baseline
        nli_res = adapter.predict(claim_text, evid_text)
        nli_preds_v.append(nli_res["verdict"])
        nli_preds_mm.append([])  # NLI alone does not classify fine-grained mismatch types.

        # Ablation: no attribute alignment
        res_no_attr = verify_atomic_claim(
            claim_obj,
            passage,
            nli_adapter=adapter,
            llm=None,
            use_attribute_alignment=False,
        )
        no_attr_v.append(str(res_no_attr.get("verdict")))
        no_attr_mm.append(list(res_no_attr.get("mismatch_categories") or []))

        # Ablation: attribute alignment ON, dual verification OFF
        res_full = verify_atomic_claim(
            claim_obj,
            passage,
            nli_adapter=adapter,
            llm=None,
            use_attribute_alignment=True,
        )
        no_dual_v.append(str(res_full.get("verdict")))
        no_dual_mm.append(list(res_full.get("mismatch_categories") or []))

        # Full CiteGuard (dual verification runs on disputed items)
        final_v = str(res_full.get("verdict"))
        if needs_dual_verification(res_full):
            dual = run_dual_verification(
                claim_obj,
                res_full,
                all_source_chunks=passage,
                nli_adapter=adapter,
                llm=None,
                use_attribute_alignment=True,
            )
            p1_for_agree.append(res_full.get("verdict"))
            p2_for_agree.append((dual.get("second_result") or {}).get("verdict"))
            if dual.get("final_verdict") in ("SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"):
                final_v = str(dual["final_verdict"])
        full_v.append(final_v)
        full_mm.append(list(res_full.get("mismatch_categories") or []))

        full_details.append(
            {
                "example_id": item["example_id"],
                "expected_verdict": expected_v,
                "predicted_verdict": final_v,
                "expected_mismatch": expected_mm,
                "predicted_mismatches": list(res_full.get("mismatch_categories") or []),
                "verdict_correct": final_v == expected_v,
                "mismatch_correct": (
                    (expected_mm is None and not res_full.get("mismatch_categories"))
                    or (expected_mm in (res_full.get("mismatch_categories") or []))
                ),
            }
        )

        if include_direct_llm_baseline and llm is not None:
            try:
                resp = llm.generate_json(
                    'Judge whether EVIDENCE supports CLAIM. Return {"verdict":"SUPPORTED|CONTRADICTED|INSUFFICIENT_EVIDENCE","mismatch_categories":[]}.',
                    f"CLAIM: {claim_text}\nEVIDENCE: {evid_text}",
                )
                llm_v.append(str(resp.get("verdict", "INSUFFICIENT_EVIDENCE")).upper())
                llm_mm.append(list(resp.get("mismatch_categories") or []))
            except Exception:
                llm_v.append("INSUFFICIENT_EVIDENCE")
                llm_mm.append([])

    v_labels = ["SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"]
    systems["retrieval_plus_nli_baseline"] = {
        "verdict_metrics": classification_metrics(y_true_v, nli_preds_v, labels=v_labels),
        "mismatch_metrics": mismatch_detection_metrics(gold_mm, nli_preds_mm),
    }
    systems["citeguard_without_attribute_alignment"] = {
        "verdict_metrics": classification_metrics(y_true_v, no_attr_v, labels=v_labels),
        "mismatch_metrics": mismatch_detection_metrics(gold_mm, no_attr_mm),
    }
    systems["citeguard_without_dual_verification"] = {
        "verdict_metrics": classification_metrics(y_true_v, no_dual_v, labels=v_labels),
        "mismatch_metrics": mismatch_detection_metrics(gold_mm, no_dual_mm),
    }
    systems["full_citeguard"] = {
        "verdict_metrics": classification_metrics(y_true_v, full_v, labels=v_labels),
        "mismatch_metrics": mismatch_detection_metrics(gold_mm, full_mm),
        "dual_verification_agreement": verification_agreement_rate(p1_for_agree, p2_for_agree),
    }
    if include_direct_llm_baseline and llm is not None:
        systems["direct_llm_baseline"] = {
            "verdict_metrics": classification_metrics(y_true_v, llm_v, labels=v_labels),
            "mismatch_metrics": mismatch_detection_metrics(gold_mm, llm_mm),
        }

    return {
        "benchmark_name": data.get("benchmark_name"),
        "is_synthetic": bool(data.get("is_synthetic", True)),
        "pair_count": len(items),
        "nli_backend": adapter.backend,
        "systems": systems,
        "details": full_details,
    }
