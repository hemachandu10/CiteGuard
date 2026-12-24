"""Consolidated CiteGuard verification reports (JSON, Markdown, HTML, PDF).

Preserves full manuscript & evidence traceability without fabricating quotes,
corrections, or citations.
"""

from __future__ import annotations

import html
import json
from typing import Any

import pymupdf


def _safe(value: Any, default: str = "N/A") -> str:
    if value is None or value == "":
        return default
    return str(value)


def render_json_report(result: dict[str, Any]) -> bytes:
    """Serialize full traceable manuscript result as UTF-8 JSON bytes."""
    return json.dumps(result, ensure_ascii=False, indent=2).encode("utf-8")


def render_markdown_report(result: dict[str, Any]) -> str:
    """Build a complete human-readable Markdown verification audit report."""
    doc = result.get("document", {})
    ver = result.get("verification") or {}
    summary = ver.get("summary") or {}
    claims = ver.get("claims") or []
    citation_aggs = ver.get("citation_aggregations") or []

    lines: list[str] = [
        "# CiteGuard — Manuscript Verification Report",
        "",
        "> **Disclaimer:** CiteGuard is an evidence-auditing framework. Verdicts reflect alignment with retrieved evidence, not absolute scientific truth.",
        "",
        "## 1. Manuscript Information",
        f"- **File:** {_safe(doc.get('original_filename'))}",
        f"- **Pages:** {_safe(doc.get('page_count'))}",
        f"- **Schema version:** {_safe(result.get('schema_version'))} (Verification: {_safe(ver.get('schema_version'))})",
        f"- **Source SHA-256:** `{_safe(result.get('source_sha256'))}`",
        "",
        "## 2. Extraction & Citation Summary",
        f"- **Extracted sentences:** {len(result.get('sentences', []))}",
        f"- **Extracted references:** {len(result.get('references', []))}",
        f"- **In-text citation occurrences:** {len(result.get('citations', []))}",
        f"- **Mapped citations:** {sum(1 for c in result.get('citations', []) if c.get('mapping_status') == 'mapped')}",
        f"- **Unresolved / ambiguous citations:** {len(result.get('unresolved_citations', []))}",
        f"- **Excluded publication metadata blocks:** {len(result.get('publication_metadata', []))}",
        "",
        "## 3. Claim Classification & Verification Summary",
        f"- **Decomposition source:** `{_safe(ver.get('decomposition_source'))}`",
        f"- **Retrieval backend:** `{_safe(ver.get('retrieval_backend'))}`",
        f"- **NLI backend:** `{_safe(ver.get('nli_backend'))}`",
        f"- **LLM provider / model:** `{_safe(ver.get('llm_provider'), 'none')}` / `{_safe(ver.get('llm_model'), 'none')}`",
        f"- **Total atomic claims:** {summary.get('total_atomic_claims', 0)}",
        f"- **Cited factual claims:** {summary.get('cited_factual_claims', 0)}",
        f"- **Uncited factual claims:** {summary.get('uncited_factual_claims', 0)}",
        f"- **Excluded non-factual statements:** {summary.get('excluded_non_factual_statements', 0)}",
        f"- **Uncertain classifications:** {summary.get('classification_uncertain_statements', 0)}",
        f"- **Supported:** {summary.get('supported_claims', 0)}",
        f"- **Contradicted:** {summary.get('contradicted_claims', 0)}",
        f"- **Insufficient evidence:** {summary.get('insufficient_evidence_claims', 0)}",
        f"- **Conflicting verification:** {summary.get('conflicting_verification_claims', 0)}",
        f"- **Partially supported citations:** {summary.get('partially_supported_citations', 0)}",
        f"- **Unavailable sources:** {summary.get('unavailable_sources', 0)}",
        f"- **Processing failures:** {summary.get('processing_failures', 0)}",
        "",
    ]

    # Citation-level aggregation
    lines.append("## 4. Citation-Level Aggregation")
    if citation_aggs:
        lines.append("| Citation | Ref IDs | Claims | Completed | Unavailable | Verdict | Mismatches |")
        lines.append("|---|---|---|---|---|---|---|")
        for agg in citation_aggs:
            lines.append(
                f"| `{agg.get('citation_marker')}` | {', '.join(agg.get('reference_ids') or []) or '—'} | "
                f"{agg.get('atomic_claim_count', 0)} | {agg.get('completed_claim_count', 0)} | "
                f"{agg.get('unavailable_claim_count', 0)} | **{_safe(agg.get('citation_verdict'), agg.get('processing_status', 'N/A'))}** | "
                f"{', '.join(agg.get('mismatch_categories') or []) or '—'} |"
            )
    else:
        lines.append("_No citation-level aggregations available._")
    lines.append("")

    def _render_claim_block(c: dict[str, Any]) -> None:
        p1 = c.get("verification_pass_1") or {}
        dual = c.get("dual_verification") or {}
        lines.append(f"### `{_safe(c.get('atomic_claim_id'))}` — {_safe(c.get('final_verdict'), p1.get('processing_status', 'NOT_EVALUATED'))}")
        lines.append(f"- **Atomic claim:** {_safe(c.get('atomic_claim_text'))}")
        lines.append(f"- **Original sentence (Page {_safe(c.get('page_number'))}, Para `{_safe(c.get('paragraph_id'))}`):** {_safe(c.get('original_sentence'))}")
        markers = c.get("attributed_citation_markers") or []
        rids = c.get("attributed_reference_ids") or []
        lines.append(f"- **Citation markers:** {', '.join(markers) or 'None'} | **Reference IDs:** {', '.join(rids) or 'None'} | **Attribution:** `{_safe(c.get('attribution_status'))}`")
        lines.append(f"- **Processing status:** `{_safe(p1.get('processing_status'))}` | **Availability:** `{_safe(p1.get('availability_level'))}`")
        if p1.get("evidence_source_title"):
            lines.append(f"- **Evidence source:** {p1.get('evidence_source_title')} (DOI: {_safe(p1.get('evidence_doi'))}, Page: {_safe(p1.get('evidence_page'))})")
        if p1.get("evidence_quote"):
            lines.append(f"- **Evidence quote (verified={p1.get('quote_verified_in_source')}):** \"{p1.get('evidence_quote')}\"")
        if p1.get("mismatch_categories"):
            lines.append(f"- **Mismatch categories:** {', '.join(p1.get('mismatch_categories'))}")
        if p1.get("attribute_comparisons"):
            lines.append("- **Scientific attribute comparisons:**")
            for comp in p1["attribute_comparisons"]:
                lines.append(
                    f"  - `{comp.get('attribute')}`: claim=`{comp.get('claim_value')}` vs evidence=`{comp.get('evidence_value')}` → **{comp.get('status')}** ({comp.get('note')})"
                )
        if p1.get("explanation"):
            lines.append(f"- **Explanation:** {p1.get('explanation')}")
        if p1.get("correction_suggestion"):
            lines.append(f"- **Suggested correction:** {p1.get('correction_suggestion')}")
        if dual.get("triggered"):
            s2 = dual.get("second_result") or {}
            lines.append(
                f"- **Dual verification:** agreement=`{dual.get('agreement_status')}`, "
                f"evidence=`{dual.get('evidence_independence')}`, model=`{dual.get('model_independence')}`, "
                f"pass2_verdict=`{_safe(s2.get('verdict'))}` — {dual.get('note')}"
            )
        if c.get("recommended_sources"):
            lines.append("- **Recommended scholarly sources:**")
            for src in c["recommended_sources"][:5]:
                lines.append(
                    f"  - [{src.get('source')}] {src.get('title')} ({_safe(src.get('year'))}) — DOI: {_safe(src.get('doi'))} URL: {_safe(src.get('url'))}"
                )
        lines.append("")

    cited_claims = [c for c in claims if c.get("claim_class") == "CITED_FACTUAL"]
    uncited_claims = [c for c in claims if c.get("claim_class") == "UNCITED_FACTUAL"]
    excluded_claims = [c for c in claims if c.get("claim_class") == "NON_FACTUAL"]
    uncertain_claims = [c for c in claims if c.get("claim_class") == "CLASSIFICATION_UNCERTAIN"]

    lines.append("## 5. Cited Factual Claim Results")
    if cited_claims:
        for c in cited_claims:
            _render_claim_block(c)
    else:
        lines.append("_No cited factual claims verified._\n")

    lines.append("## 6. Uncited Factual Claim Results")
    if uncited_claims:
        for c in uncited_claims:
            _render_claim_block(c)
    else:
        lines.append("_No uncited factual claims verified._\n")

    lines.append("## 7. Excluded Non-Factual Statements")
    if excluded_claims:
        for c in excluded_claims:
            lines.append(f"- `{c.get('atomic_claim_id')}` (p.{_safe(c.get('page_number'))}): {c.get('atomic_claim_text')} — _{c.get('classification_reason')}_")
    else:
        lines.append("_None excluded._")
    lines.append("")

    if uncertain_claims:
        lines.append("## 8. Classification Uncertain (For Review)")
        for c in uncertain_claims:
            lines.append(f"- `{c.get('atomic_claim_id')}` (p.{_safe(c.get('page_number'))}): {c.get('atomic_claim_text')} — _{c.get('classification_reason')}_")
        lines.append("")

    lines.append("## 9. Processing Warnings & Limitations")
    all_warnings = list(result.get("warnings") or []) + list(ver.get("warnings") or [])
    if all_warnings:
        for w in all_warnings:
            lines.append(f"- {w}")
    else:
        lines.append("- No processing warnings recorded.")
    lines.append("- Unaccessible sources are reported as `SOURCE_UNAVAILABLE` rather than `CONTRADICTED`.")
    lines.append("- Default lightweight retrieval (`bm25_tfidf`) and lexical heuristic NLI may miss subtle paraphrases compared with neural models or full-text PDF verification.")
    lines.append("")
    return "\n".join(lines)


def render_html_report(result: dict[str, Any]) -> str:
    """Build a self-contained printable HTML verification report."""
    md = render_markdown_report(result)
    doc_name = html.escape(_safe(result.get("document", {}).get("original_filename"), "Manuscript"))
    ver = result.get("verification") or {}
    summary = ver.get("summary") or {}
    claims = ver.get("claims") or []

    def _badge(val: Any) -> str:
        text = _safe(val, "N/A")
        color = {
            "SUPPORTED": "#166534",
            "CONTRADICTED": "#991b1b",
            "PARTIALLY_SUPPORTED": "#9a3412",
            "INSUFFICIENT_EVIDENCE": "#854d0e",
            "CONFLICTING_VERIFICATION": "#6b21a8",
            "SOURCE_UNAVAILABLE": "#374151",
        }.get(text, "#374151")
        return f'<span style="background:{color};color:#fff;padding:2px 8px;border-radius:10px;font-size:12px;">{html.escape(text)}</span>'

    claim_rows = []
    for c in claims:
        if c.get("claim_class") not in ("CITED_FACTUAL", "UNCITED_FACTUAL"):
            continue
        p1 = c.get("verification_pass_1") or {}
        v = c.get("final_verdict") or p1.get("processing_status")
        mm = ", ".join(p1.get("mismatch_categories") or []) or "—"
        claim_rows.append(
            f"<tr>"
            f"<td><code>{html.escape(_safe(c.get('atomic_claim_id')))}</code></td>"
            f"<td>{html.escape(_safe(c.get('claim_class')))}</td>"
            f"<td>{html.escape(_safe(c.get('atomic_claim_text')))}</td>"
            f"<td>{html.escape(', '.join(c.get('attributed_citation_markers') or []) or 'None')}</td>"
            f"<td>{_badge(v)}</td>"
            f"<td>{html.escape(mm)}</td>"
            f"<td>{html.escape(_safe(p1.get('explanation'), ''))}</td>"
            f"</tr>"
        )

    table_html = (
        "<table><thead><tr><th>ID</th><th>Class</th><th>Atomic Claim</th><th>Citation</th><th>Verdict</th><th>Mismatches</th><th>Explanation</th></tr></thead><tbody>"
        + "".join(claim_rows)
        + "</tbody></table>"
        if claim_rows
        else "<p><em>No verified factual claims in this result.</em></p>"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>CiteGuard Report — {doc_name}</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 28px; color: #1f2937; line-height: 1.45; }}
  h1 {{ margin-bottom: 4px; color: #111827; }}
  .disclaimer {{ background: #f3f4f6; border-left: 4px solid #2563eb; padding: 10px 14px; margin: 12px 0 20px; font-size: 13px; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 20px; }}
  .card {{ border: 1px solid #e5e7eb; border-radius: 8px; padding: 10px 12px; }}
  .card .num {{ font-size: 22px; font-weight: bold; }}
  .card .lbl {{ font-size: 12px; color: #4b5563; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; margin-bottom: 20px; }}
  th, td {{ border: 1px solid #d1d5db; padding: 7px 9px; text-align: left; vertical-align: top; }}
  th {{ background: #f9fafb; }}
  pre {{ background: #f9fafb; border: 1px solid #e5e7eb; padding: 12px; white-space: pre-wrap; font-size: 12px; }}
</style>
</head>
<body>
  <h1>CiteGuard Verification Report</h1>
  <div><strong>Manuscript:</strong> {doc_name} | <strong>Pages:</strong> {html.escape(_safe(result.get('document', {}).get('page_count')))}</div>
  <div class="disclaimer">CiteGuard is an evidence-auditing framework. Verdicts indicate alignment with retrieved evidence, not absolute scientific truth.</div>
  <div class="grid">
    <div class="card"><div class="num">{summary.get('cited_factual_claims', 0)}</div><div class="lbl">Cited factual</div></div>
    <div class="card"><div class="num">{summary.get('uncited_factual_claims', 0)}</div><div class="lbl">Uncited factual</div></div>
    <div class="card"><div class="num">{summary.get('supported_claims', 0)}</div><div class="lbl">Supported</div></div>
    <div class="card"><div class="num">{summary.get('contradicted_claims', 0)}</div><div class="lbl">Contradicted</div></div>
    <div class="card"><div class="num">{summary.get('insufficient_evidence_claims', 0)}</div><div class="lbl">Insufficient evidence</div></div>
    <div class="card"><div class="num">{summary.get('partially_supported_citations', 0)}</div><div class="lbl">Partially supported cites</div></div>
    <div class="card"><div class="num">{summary.get('excluded_non_factual_statements', 0)}</div><div class="lbl">Excluded non-factual</div></div>
    <div class="card"><div class="num">{summary.get('unavailable_sources', 0)}</div><div class="lbl">Unavailable sources</div></div>
  </div>
  <h2>Claim-Level Verification Results</h2>
  {table_html}
  <h2>Full Traceable Markdown Summary</h2>
  <pre>{html.escape(md)}</pre>
</body>
</html>"""


def render_pdf_report(result: dict[str, Any]) -> bytes:
    """Render a clean downloadable PDF report via PyMuPDF (zero extra deps)."""
    md_text = render_markdown_report(result)
    doc = pymupdf.open()
    try:
        margin = 45
        page_w, page_h = 595, 842  # A4
        usable_w = page_w - 2 * margin
        y = margin
        page = doc.new_page(width=page_w, height=page_h)
        font_size = 9.0
        line_h = 12.5

        for raw_line in md_text.splitlines():
            clean_line = raw_line.replace("**", "").replace("`", "")
            if clean_line.startswith("# "):
                size = 14.0
                text = clean_line[2:].strip()
            elif clean_line.startswith("## "):
                size = 11.5
                text = clean_line[3:].strip()
                y += 4
            elif clean_line.startswith("### "):
                size = 10.0
                text = clean_line[4:].strip()
                y += 2
            else:
                size = font_size
                text = clean_line

            # Wrap long lines conservatively by character width
            max_chars = max(40, int(usable_w / (size * 0.52)))
            chunks = [text[i : i + max_chars] for i in range(0, len(text), max_chars)] or [""]
            for chunk in chunks:
                if y + line_h > page_h - margin:
                    page = doc.new_page(width=page_w, height=page_h)
                    y = margin
                page.insert_text((margin, y), chunk, fontsize=size, fontname="helv")
                y += max(line_h, size + 3)

        return doc.tobytes()
    finally:
        doc.close()
