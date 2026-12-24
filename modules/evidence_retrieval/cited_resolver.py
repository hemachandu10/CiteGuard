"""Exact cited-reference resolution (local PDF first, then online scholarly APIs).

Returns SOURCE_UNAVAILABLE when inaccessible — never marks a claim CONTRADICTED
because a reference paper could not be fetched.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Callable

import pymupdf
import requests

from modules.evidence_retrieval.scholarly_sources import (
    SCHOLARLY_SOURCES,
    search_multi_source,
    title_matches,
)


_ARXIV_ID_RE = re.compile(r"(?:arXiv[:\s]*|abs/|arxiv\.org/(?:abs|pdf)/)(\d{4}\.\d{4,5})(?:v\d+)?", re.IGNORECASE)
_DOI_RE = re.compile(r"(10\.\d{4,}/[^\s,;]+)")


def _extract_pdf_pages_from_bytes(pdf_bytes: bytes) -> list[dict[str, Any]]:
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    pages = []
    try:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            if text.strip():
                pages.append({"page_number": i, "text": text})
    finally:
        doc.close()
    return pages


def _extract_pdf_pages_from_file(path: Path) -> list[dict[str, Any]]:
    return _extract_pdf_pages_from_bytes(path.read_bytes())


def _find_local_pdf(reference: dict[str, Any], local_pdf_dir: Path | None) -> Path | None:
    if not local_pdf_dir or not local_pdf_dir.is_dir():
        return None
    ref_id = str(reference.get("reference_id") or "").strip().lower()
    raw = str(reference.get("original_text") or "")
    arxiv_m = _ARXIV_ID_RE.search(raw)
    title_hint = str(reference.get("title") or "").strip()

    pdfs = sorted(local_pdf_dir.glob("*.pdf"))
    for pdf in pdfs:
        stem = pdf.stem.lower()
        if ref_id and (stem == ref_id or stem == f"ref_{ref_id}" or stem == f"ref-{ref_id}"):
            return pdf
        if arxiv_m and arxiv_m.group(1) in stem:
            return pdf
        if title_hint and title_matches(title_hint, pdf.stem.replace("_", " ").replace("-", " "), min_overlap=0.6):
            return pdf
    return None


def _fetch_arxiv_pdf_pages(arxiv_id: str, timeout: int = 20) -> list[dict[str, Any]]:
    try:
        resp = requests.get(
            f"https://arxiv.org/pdf/{arxiv_id}",
            timeout=timeout,
            headers={"User-Agent": "CiteGuard/1.0"},
        )
        if resp.status_code == 200 and resp.content.startswith(b"%PDF"):
            return _extract_pdf_pages_from_bytes(resp.content)
    except Exception:
        return []
    return []


def _fetch_unpaywall_pdf_pages(doi: str, timeout: int = 15) -> tuple[list[dict[str, Any]], str | None]:
    email = os.getenv("UNPAYWALL_EMAIL", "").strip()
    if not email:
        return [], None
    try:
        resp = requests.get(
            f"https://api.unpaywall.org/v2/{doi}",
            params={"email": email},
            timeout=timeout,
            headers={"User-Agent": "CiteGuard/1.0"},
        )
        if resp.status_code != 200:
            return [], None
        best = resp.json().get("best_oa_location") or {}
        pdf_url = best.get("url_for_pdf") if isinstance(best, dict) else None
        if not pdf_url:
            return [], None
        presp = requests.get(pdf_url, timeout=20, headers={"User-Agent": "CiteGuard/1.0"})
        if presp.status_code == 200 and presp.content.startswith(b"%PDF"):
            return _extract_pdf_pages_from_bytes(presp.content), pdf_url
    except Exception:
        return [], None
    return [], None


def resolve_cited_reference(
    reference: dict[str, Any],
    *,
    local_pdf_dir: Path | None = None,
    allow_online: bool = False,
    cache_dir: Path | None = None,
    provided_evidence_map: dict[str, dict[str, Any]] | None = None,
    search_fn: Callable[..., list[dict[str, Any]]] = search_multi_source,
) -> dict[str, Any]:
    """Resolve an exact bibliography reference into page-traceable text evidence.

    Resolution order:
    1. Caller-supplied evidence map (useful for deterministic testing & manual uploads)
    2. Local PDF directory matching ref ID, arXiv ID, or title
    3. Online lookup (only when allow_online=True):
       a. arXiv PDF if arXiv ID present
       b. Unpaywall OA PDF if DOI + UNPAYWALL_EMAIL set
       c. Title-guarded search across OpenAlex/arXiv/Semantic Scholar/PubMed/Europe PMC
    """
    ref_id = str(reference.get("reference_id") or "")
    raw = str(reference.get("original_text") or "")
    title = str(reference.get("title") or "").strip()
    doi = reference.get("doi")
    if not doi:
        doi_m = _DOI_RE.search(raw)
        doi = doi_m.group(1).rstrip(".") if doi_m else None

    # 1. Provided evidence map
    if provided_evidence_map and ref_id in provided_evidence_map:
        supplied = provided_evidence_map[ref_id]
        pages = supplied.get("pages")
        if not pages and supplied.get("text"):
            pages = [{"page_number": supplied.get("page_number", 1), "text": supplied["text"]}]
        if pages:
            return {
                "reference_id": ref_id,
                "status": "AVAILABLE",
                "availability_level": supplied.get("availability_level", "FULL_TEXT"),
                "source_type": supplied.get("source_type", "provided_source"),
                "title": supplied.get("title") or title or raw[:120],
                "doi": supplied.get("doi") or doi,
                "url": supplied.get("url"),
                "pages": pages,
                "reason": None,
            }

    # 2. Local PDF directory
    local_pdf = _find_local_pdf(reference, local_pdf_dir)
    if local_pdf is not None:
        try:
            pages = _extract_pdf_pages_from_file(local_pdf)
            if pages:
                return {
                    "reference_id": ref_id,
                    "status": "AVAILABLE",
                    "availability_level": "FULL_TEXT",
                    "source_type": "local_pdf",
                    "title": title or local_pdf.stem,
                    "doi": doi,
                    "url": str(local_pdf),
                    "pages": pages,
                    "reason": None,
                }
        except Exception as error:
            return {
                "reference_id": ref_id,
                "status": "EXTRACTION_FAILED",
                "availability_level": "UNAVAILABLE",
                "source_type": "local_pdf",
                "title": title or local_pdf.stem,
                "doi": doi,
                "url": str(local_pdf),
                "pages": [],
                "reason": f"Failed to extract local PDF: {error}",
            }

    if not allow_online:
        return {
            "reference_id": ref_id,
            "status": "SOURCE_UNAVAILABLE",
            "availability_level": "UNAVAILABLE",
            "source_type": "none",
            "title": title or raw[:120],
            "doi": doi,
            "url": None,
            "pages": [],
            "reason": "Exact referenced paper not available locally and online lookup is disabled.",
        }

    # 3a. Direct arXiv PDF
    arxiv_m = _ARXIV_ID_RE.search(raw)
    if arxiv_m:
        aid = arxiv_m.group(1)
        pages = _fetch_arxiv_pdf_pages(aid)
        if pages:
            return {
                "reference_id": ref_id,
                "status": "AVAILABLE",
                "availability_level": "FULL_TEXT",
                "source_type": "arxiv_pdf",
                "title": title or f"arXiv:{aid}",
                "doi": doi,
                "url": f"https://arxiv.org/abs/{aid}",
                "pages": pages,
                "reason": None,
            }

    # 3b. Unpaywall OA PDF
    if doi:
        pages, pdf_url = _fetch_unpaywall_pdf_pages(doi)
        if pages:
            return {
                "reference_id": ref_id,
                "status": "AVAILABLE",
                "availability_level": "FULL_TEXT",
                "source_type": "unpaywall_oa_pdf",
                "title": title or doi,
                "doi": doi,
                "url": pdf_url or f"https://doi.org/{doi}",
                "pages": pages,
                "reason": None,
            }

    # 3c. Title-guarded multi-source search
    query = title or re.sub(r"[^\w\s]", " ", raw).strip()[:160]
    if query:
        hits = search_fn(
            query,
            sources=SCHOLARLY_SOURCES,
            max_per_source=2,
            cache_dir=cache_dir,
        )
        for hit in hits:
            hit_doi = (hit.get("doi") or "").strip().lower()
            exact_doi = bool(doi and hit_doi and doi.strip().lower() == hit_doi)
            hit_title = str(hit.get("title") or "")
            if not (exact_doi or (title and title_matches(title, hit_title, min_overlap=0.55))):
                continue
            abstract = str(hit.get("abstract") or "").strip()
            full_text = str(hit.get("full_text") or "").strip()
            if full_text:
                return {
                    "reference_id": ref_id,
                    "status": "AVAILABLE",
                    "availability_level": "FULL_TEXT",
                    "source_type": hit.get("source", "scholarly_api"),
                    "title": hit_title or title,
                    "doi": hit.get("doi") or doi,
                    "url": hit.get("url"),
                    "pages": [{"page_number": None, "text": full_text}],
                    "reason": None,
                }
            if abstract:
                return {
                    "reference_id": ref_id,
                    "status": "AVAILABLE",
                    "availability_level": "ABSTRACT_ONLY",
                    "source_type": hit.get("source", "scholarly_api"),
                    "title": hit_title or title,
                    "doi": hit.get("doi") or doi,
                    "url": hit.get("url"),
                    "pages": [{"page_number": None, "text": abstract}],
                    "reason": "Full text unavailable; using verified abstract only.",
                }

    return {
        "reference_id": ref_id,
        "status": "SOURCE_UNAVAILABLE",
        "availability_level": "UNAVAILABLE",
        "source_type": "online_lookup",
        "title": title or raw[:120],
        "doi": doi,
        "url": None,
        "pages": [],
        "reason": "No matching exact referenced paper with readable text or abstract was found.",
    }
