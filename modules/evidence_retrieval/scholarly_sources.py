"""Official-API adapters for 5 scholarly sources (zero fabricated metadata).

Sources implemented:
1. arXiv (export.arxiv.org Atom API)
2. OpenAlex (api.openalex.org/works)
3. Semantic Scholar (api.semanticscholar.org Graph API)
4. PubMed (NCBI E-utilities esearch/efetch XML)
5. Europe PMC (www.ebi.ac.uk/europepmc REST API)

Design note:
- Uses title-overlap relevance guards (concept inspired by HallucinationNerd)
  so unrelated top hits are rejected rather than falsely matched.
- Respects polite rate limits and never caches failed responses.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable

import requests


SCHOLARLY_SOURCES = ("openalex", "arxiv", "semantic_scholar", "pubmed", "europe_pmc")

_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "into", "using",
    "based", "study", "analysis", "approach", "method", "paper", "towards",
    "toward", "via", "over", "under", "between", "effect", "effects",
}

_last_request_by_source: dict[str, float] = {}
_MIN_INTERVAL = 0.35
_DEFAULT_UA = "CiteGuard/1.0 (academic citation audit framework)"


def _rate_limit(source: str) -> None:
    now = time.time()
    prev = _last_request_by_source.get(source, 0.0)
    wait = _MIN_INTERVAL - (now - prev)
    if wait > 0:
        time.sleep(wait)
    _last_request_by_source[source] = time.time()


def _sig_tokens(text: str) -> set[str]:
    return {
        w
        for w in re.sub(r"[^\w\s]", " ", (text or "").lower()).split()
        if len(w) > 3 and w not in _STOPWORDS
    }


def title_matches(query: str, candidate_title: str, min_overlap: float = 0.5) -> bool:
    """Return True only when candidate_title genuinely overlaps with query."""
    q_toks = _sig_tokens(query)
    t_toks = _sig_tokens(candidate_title)
    if not q_toks or not t_toks:
        return False
    return (len(q_toks & t_toks) / len(q_toks)) >= min_overlap


def _reconstruct_openalex_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    if not isinstance(inverted_index, dict) or not inverted_index:
        return ""
    pos_map: dict[int, str] = {}
    for word, positions in inverted_index.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int):
                pos_map[pos] = word
    if not pos_map:
        return ""
    return " ".join(pos_map[i] for i in sorted(pos_map))


def _record(
    *,
    source: str,
    paper_id: str,
    title: str,
    authors: str = "",
    year: str | int | None = None,
    doi: str | None = None,
    url: str | None = None,
    abstract: str = "",
    full_text: str = "",
    pdf_url: str | None = None,
) -> dict[str, Any]:
    if full_text and len(full_text.strip()) > 100:
        availability = "FULL_TEXT"
    elif abstract and len(abstract.strip()) > 30:
        availability = "ABSTRACT_ONLY"
    else:
        availability = "METADATA_ONLY"
    return {
        "source": source,
        "paper_id": paper_id,
        "title": title.strip(),
        "authors": authors.strip(),
        "year": str(year) if year is not None else None,
        "doi": doi.strip() if doi else None,
        "url": url,
        "pdf_url": pdf_url,
        "abstract": abstract.strip(),
        "full_text": full_text.strip(),
        "availability_level": availability,
    }


def search_arxiv(query: str, *, max_results: int = 3, timeout: int = 15) -> list[dict[str, Any]]:
    """Search arXiv Atom API and return normalized metadata + abstract records."""
    clean_q = re.sub(r"[^\w\s]", " ", (query or "")).strip()[:160]
    if not clean_q:
        return []
    _rate_limit("arxiv")
    url = (
        "https://export.arxiv.org/api/query?"
        f"search_query=all:{urllib.parse.quote(clean_q)}&max_results={max(1, min(max_results, 10))}"
    )
    try:
        resp = requests.get(url, timeout=timeout, headers={"User-Agent": _DEFAULT_UA})
        if resp.status_code != 200:
            return []
        root = ET.fromstring(resp.text)
    except Exception:
        return []

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    results: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", ns):
        title_el = entry.find("atom:title", ns)
        summary_el = entry.find("atom:summary", ns)
        id_el = entry.find("atom:id", ns)
        pub_el = entry.find("atom:published", ns)
        authors = [
            (a.findtext("atom:name", default="", namespaces=ns) or "").strip()
            for a in entry.findall("atom:author", ns)
        ]
        title = re.sub(r"\s+", " ", title_el.text or "").strip() if title_el is not None else ""
        abstract = re.sub(r"\s+", " ", summary_el.text or "").strip() if summary_el is not None else ""
        entry_url = (id_el.text or "").strip() if id_el is not None else ""
        year = (pub_el.text or "")[:4] if pub_el is not None and pub_el.text else None
        arxiv_match = re.search(r"(\d{4}\.\d{4,5})(?:v\d+)?", entry_url)
        arxiv_id = arxiv_match.group(1) if arxiv_match else entry_url
        if not title:
            continue
        results.append(
            _record(
                source="arxiv",
                paper_id=f"arxiv:{arxiv_id}",
                title=title,
                authors=", ".join(a for a in authors if a),
                year=year,
                url=entry_url or None,
                pdf_url=f"https://arxiv.org/pdf/{arxiv_id}" if arxiv_match else None,
                abstract=abstract,
            )
        )
    return results


def search_openalex(query: str, *, max_results: int = 3, timeout: int = 15) -> list[dict[str, Any]]:
    """Search OpenAlex works API and reconstruct abstracts from inverted index."""
    clean_q = re.sub(r"\s+", " ", (query or "")).strip()[:200]
    if not clean_q:
        return []
    _rate_limit("openalex")
    try:
        resp = requests.get(
            "https://api.openalex.org/works",
            params={"search": clean_q, "per-page": max(1, min(max_results, 10))},
            headers={"User-Agent": _DEFAULT_UA},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return []
        works = resp.json().get("results", []) or []
    except Exception:
        return []

    results: list[dict[str, Any]] = []
    for work in works:
        title = str(work.get("display_name") or "").strip()
        if not title:
            continue
        doi_raw = work.get("doi") or ""
        doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", str(doi_raw)).strip() or None
        authors = [
            str(a.get("author", {}).get("display_name") or "").strip()
            for a in (work.get("authorships") or [])[:8]
            if isinstance(a, dict)
        ]
        abstract = _reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
        best_oa = work.get("best_oa_location") or {}
        pdf_url = best_oa.get("pdf_url") if isinstance(best_oa, dict) else None
        landing = best_oa.get("landing_page_url") if isinstance(best_oa, dict) else None
        work_id = str(work.get("id") or title)
        results.append(
            _record(
                source="openalex",
                paper_id=work_id,
                title=title,
                authors=", ".join(a for a in authors if a),
                year=work.get("publication_year"),
                doi=doi,
                url=landing or work_id,
                pdf_url=pdf_url,
                abstract=abstract,
            )
        )
    return results


def search_semantic_scholar(query: str, *, max_results: int = 3, timeout: int = 15) -> list[dict[str, Any]]:
    """Search Semantic Scholar Graph API (works with or without optional API key)."""
    clean_q = re.sub(r"\s+", " ", (query or "")).strip()[:200]
    if not clean_q:
        return []
    _rate_limit("semantic_scholar")
    headers = {"User-Agent": _DEFAULT_UA}
    api_key = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "").strip()
    if api_key:
        headers["x-api-key"] = api_key
    try:
        resp = requests.get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            params={
                "query": clean_q,
                "limit": max(1, min(max_results, 10)),
                "fields": "paperId,title,authors,year,abstract,externalIds,url,openAccessPdf",
            },
            headers=headers,
            timeout=timeout,
        )
        if resp.status_code != 200:
            return []
        papers = resp.json().get("data", []) or []
    except Exception:
        return []

    results: list[dict[str, Any]] = []
    for paper in papers:
        title = str(paper.get("title") or "").strip()
        if not title:
            continue
        ext_ids = paper.get("externalIds") or {}
        doi = ext_ids.get("DOI") if isinstance(ext_ids, dict) else None
        oa_pdf = paper.get("openAccessPdf") or {}
        pdf_url = oa_pdf.get("url") if isinstance(oa_pdf, dict) else None
        authors = [
            str(a.get("name") or "").strip()
            for a in (paper.get("authors") or [])[:8]
            if isinstance(a, dict)
        ]
        results.append(
            _record(
                source="semantic_scholar",
                paper_id=f"s2:{paper.get('paperId', '')}",
                title=title,
                authors=", ".join(a for a in authors if a),
                year=paper.get("year"),
                doi=doi,
                url=paper.get("url"),
                pdf_url=pdf_url,
                abstract=str(paper.get("abstract") or ""),
            )
        )
    return results


def search_pubmed(query: str, *, max_results: int = 3, timeout: int = 15) -> list[dict[str, Any]]:
    """Search PubMed via NCBI E-utilities esearch + efetch XML."""
    clean_q = re.sub(r"\s+", " ", (query or "")).strip()[:200]
    if not clean_q:
        return []
    _rate_limit("pubmed")
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    params: dict[str, Any] = {
        "db": "pubmed",
        "term": clean_q,
        "retmax": max(1, min(max_results, 10)),
        "retmode": "json",
    }
    email = os.getenv("NCBI_EMAIL", "").strip()
    if email:
        params["email"] = email
    try:
        resp = requests.get(f"{base}/esearch.fcgi", params=params, timeout=timeout, headers={"User-Agent": _DEFAULT_UA})
        if resp.status_code != 200:
            return []
        ids = resp.json().get("esearchresult", {}).get("idlist", []) or []
        if not ids:
            return []
        _rate_limit("pubmed")
        fparams: dict[str, Any] = {"db": "pubmed", "id": ",".join(ids), "retmode": "xml"}
        if email:
            fparams["email"] = email
        fresp = requests.get(f"{base}/efetch.fcgi", params=fparams, timeout=timeout, headers={"User-Agent": _DEFAULT_UA})
        if fresp.status_code != 200:
            return []
        root = ET.fromstring(fresp.content)
    except Exception:
        return []

    results: list[dict[str, Any]] = []
    for article in root.findall(".//PubmedArticle"):
        pmid_el = article.find(".//PMID")
        title_el = article.find(".//ArticleTitle")
        year_el = article.find(".//JournalIssue/PubDate/Year")
        abstract_els = article.findall(".//AbstractText")
        doi = None
        for aid in article.findall(".//ArticleId"):
            if aid.attrib.get("IdType") == "doi" and aid.text:
                doi = aid.text.strip()
                break
        authors = []
        for au in article.findall(".//Author")[:8]:
            last = (au.findtext("LastName") or "").strip()
            init = (au.findtext("Initials") or "").strip()
            if last:
                authors.append(f"{last} {init}".strip())
        pmid = "".join(pmid_el.itertext()).strip() if pmid_el is not None else ""
        title = "".join(title_el.itertext()).strip() if title_el is not None else ""
        abstract = " ".join("".join(e.itertext()).strip() for e in abstract_els).strip()
        year = "".join(year_el.itertext()).strip() if year_el is not None else None
        if not title:
            continue
        results.append(
            _record(
                source="pubmed",
                paper_id=f"pmid:{pmid}" if pmid else title,
                title=title,
                authors=", ".join(authors),
                year=year,
                doi=doi,
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else None,
                abstract=abstract,
            )
        )
    return results


def search_europe_pmc(query: str, *, max_results: int = 3, timeout: int = 15) -> list[dict[str, Any]]:
    """Search Europe PMC REST API for open-access abstracts and metadata."""
    clean_q = re.sub(r"\s+", " ", (query or "")).strip()[:200]
    if not clean_q:
        return []
    _rate_limit("europe_pmc")
    try:
        resp = requests.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            params={
                "query": clean_q,
                "format": "json",
                "pageSize": max(1, min(max_results, 10)),
                "resultType": "core",
            },
            headers={"User-Agent": _DEFAULT_UA},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return []
        items = resp.json().get("resultList", {}).get("result", []) or []
    except Exception:
        return []

    results: list[dict[str, Any]] = []
    for item in items:
        title = str(item.get("title") or "").strip()
        if not title:
            continue
        pmcid = item.get("pmcid")
        pmid = item.get("pmid")
        doi = item.get("doi")
        url = (
            f"https://europepmc.org/article/PMC/{pmcid}"
            if pmcid
            else (f"https://europepmc.org/article/MED/{pmid}" if pmid else None)
        )
        results.append(
            _record(
                source="europe_pmc",
                paper_id=f"epmc:{pmcid or pmid or item.get('id', title)}",
                title=title,
                authors=str(item.get("authorString") or ""),
                year=item.get("pubYear"),
                doi=doi,
                url=url,
                abstract=str(item.get("abstractText") or ""),
            )
        )
    return results


_ADAPTERS: dict[str, Callable[..., list[dict[str, Any]]]] = {
    "openalex": search_openalex,
    "arxiv": search_arxiv,
    "semantic_scholar": search_semantic_scholar,
    "pubmed": search_pubmed,
    "europe_pmc": search_europe_pmc,
}


def _scholarly_ttl_seconds() -> float:
    import os
    try:
        days = float(os.getenv("CITEGUARD_SCHOLARLY_CACHE_TTL_DAYS", "7"))
    except ValueError:
        days = 7.0
    return max(0.0, days) * 86400.0


def search_multi_source(
    query: str,
    *,
    sources: tuple[str, ...] = SCHOLARLY_SOURCES,
    max_per_source: int = 2,
    cache_dir: Path | None = None,
    ttl_seconds: float | None = None,
    adapters: dict[str, Callable[..., list[dict[str, Any]]]] | None = None,
) -> list[dict[str, Any]]:
    """Query multiple scholarly sources and return deduplicated results.

    Caches ONLY non-empty results so transient outages retry later.
    Uses normalized query keys to avoid duplicate cache entries, atomic writes,
    and configurable TTL expiration (`CITEGUARD_SCHOLARLY_CACHE_TTL_DAYS`).
    """
    import os
    import time

    active = adapters or _ADAPTERS
    norm_query = " ".join((query or "").strip().lower().split())
    cache_key = hashlib.sha256(
        json.dumps({"q": norm_query, "sources": sorted(sources), "k": max_per_source}, sort_keys=True).encode("utf-8")
    ).hexdigest()
    ttl = _scholarly_ttl_seconds() if ttl_seconds is None else max(0.0, float(ttl_seconds))
    cache_path = (cache_dir / f"scholarly_{cache_key}.json") if cache_dir else None
    if cache_path and cache_path.is_file():
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            cached_at = cache_path.stat().st_mtime
            items: Any = raw
            if isinstance(raw, dict) and isinstance(raw.get("results"), list):
                items = raw["results"]
                if isinstance(raw.get("cached_at"), (int, float)):
                    cached_at = float(raw["cached_at"])
            is_fresh = ttl == 0.0 or (time.time() - cached_at) <= ttl
            if is_fresh and isinstance(items, list) and items:
                return items
        except (OSError, json.JSONDecodeError):
            pass

    combined: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for src in sources:
        fn = active.get(src)
        if fn is None:
            continue
        try:
            hits = fn(query, max_results=max_per_source)
        except Exception:
            hits = []
        for hit in hits:
            dedup = (hit.get("doi") or hit.get("title") or "").strip().lower()
            if dedup and dedup in seen_keys:
                continue
            if dedup:
                seen_keys.add(dedup)
            combined.append(hit)

    if combined and cache_path:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)  # type: ignore[union-attr]
            tmp = cache_path.with_suffix(f".{os.getpid()}.tmp")
            payload = {"cached_at": time.time(), "results": combined}
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, cache_path)
        except OSError:
            pass
    return combined
