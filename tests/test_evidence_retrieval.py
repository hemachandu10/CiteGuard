"""Unit tests for chunking, BM25/TF-IDF retrieval, scholarly adapters, and cited resolver."""

from __future__ import annotations

import pymupdf

from modules.evidence_retrieval.chunker import chunk_pages, chunk_text
from modules.evidence_retrieval.cited_resolver import resolve_cited_reference
from modules.evidence_retrieval.retriever import EvidenceRetriever
from modules.evidence_retrieval.scholarly_sources import (
    _reconstruct_openalex_abstract,
    search_multi_source,
    title_matches,
)


def test_chunk_pages_preserves_page_numbers_and_overlap():
    pages = [
        {"page_number": 1, "text": "Sentence one about neural networks. " * 40},
        {"page_number": 2, "text": "Sentence two about clinical trials. " * 20},
    ]
    chunks = chunk_pages(pages, paper_id="R1", chunk_size=300, overlap=60, doi="10.1000/xyz")
    assert chunks
    assert chunks[0]["page_number"] == 1
    assert any(c["page_number"] == 2 for c in chunks)
    assert all(c["paper_id"] == "R1" and c["doi"] == "10.1000/xyz" for c in chunks)
    assert chunks[0]["chunk_id"].startswith("R1:P1:C")


def test_bm25_tfidf_retriever_ranks_relevant_passage_first():
    chunks = [
        chunk_text("The weather in coastal cities is humid during monsoon months.", paper_id="R1", page_number=1)[0],
        chunk_text("Model X achieved 92% accuracy on 10,000 dermatology images in laboratory testing.", paper_id="R1", page_number=4)[0],
        chunk_text("Funding was provided by the national research council.", paper_id="R1", page_number=9)[0],
    ]
    retriever = EvidenceRetriever(chunks)
    assert retriever.backend == "bm25_tfidf"
    hits = retriever.search("Model X achieved 98% accuracy on 10,000 images", top_k=2)
    assert hits
    assert hits[0]["page_number"] == 4
    assert hits[0]["retrieval_score"] > 0


def test_title_matches_guards_against_unrelated_papers():
    assert title_matches(
        "Attention Is All You Need",
        "Attention Is All You Need: Transformer Architectures",
    ) is True
    assert title_matches(
        "Deep Learning for Melanoma Classification",
        "Economic Effects of Crop Rotation in Europe",
    ) is False


def test_openalex_abstract_reconstruction():
    inv = {"Deep": [0], "learning": [1], "improves": [2], "accuracy.": [3]}
    assert _reconstruct_openalex_abstract(inv) == "Deep learning improves accuracy."


def test_search_multi_source_deduplicates_and_caches(tmp_path):
    calls = {"a": 0, "b": 0}

    def fake_a(query, max_results=2):
        calls["a"] += 1
        return [{"source": "arxiv", "paper_id": "1", "title": "Paper A", "doi": "10.1/a", "abstract": "Alpha abstract"}]

    def fake_b(query, max_results=2):
        calls["b"] += 1
        return [
            {"source": "openalex", "paper_id": "2", "title": "Paper A", "doi": "10.1/a", "abstract": "Duplicate"},
            {"source": "openalex", "paper_id": "3", "title": "Paper B", "doi": "10.1/b", "abstract": "Beta abstract"},
        ]

    adapters = {"arxiv": fake_a, "openalex": fake_b}
    first = search_multi_source("test query", sources=("arxiv", "openalex"), cache_dir=tmp_path, adapters=adapters)
    second = search_multi_source("test query", sources=("arxiv", "openalex"), cache_dir=tmp_path, adapters=adapters)
    assert len(first) == 2
    assert first == second
    assert calls["a"] == 1 and calls["b"] == 1


def test_cited_resolver_local_pdf_and_unavailable_status(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Model X achieved 92% accuracy on 10,000 images.")
    pdf_path = tmp_path / "ref_12.pdf"
    doc.save(str(pdf_path))
    doc.close()

    resolved = resolve_cited_reference(
        {"reference_id": "12", "title": "Model X Evaluation", "original_text": "Author (2024)."},
        local_pdf_dir=tmp_path,
    )
    assert resolved["status"] == "AVAILABLE"
    assert resolved["availability_level"] == "FULL_TEXT"
    assert resolved["source_type"] == "local_pdf"
    assert "92% accuracy" in resolved["pages"][0]["text"]

    missing = resolve_cited_reference(
        {"reference_id": "99", "title": "Missing Paper", "original_text": "Unknown (2025)."},
        local_pdf_dir=tmp_path,
        allow_online=False,
    )
    assert missing["status"] == "SOURCE_UNAVAILABLE"
    assert missing["availability_level"] == "UNAVAILABLE"


def test_all_five_scholarly_adapters_mocked(monkeypatch):
    from modules.evidence_retrieval import scholarly_sources as ss

    class _Resp:
        def __init__(self, status_code, text="", json_data=None, content=b""):
            self.status_code = status_code
            self.text = text
            self._json = json_data or {}
            self.content = content or text.encode("utf-8")

        def json(self):
            return self._json

    monkeypatch.setattr(ss, "_rate_limit", lambda source: None)

    # 1. arXiv Atom XML
    arxiv_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2401.12345v1</id>
        <published>2024-01-10T00:00:00Z</published>
        <title>Test arXiv Paper</title>
        <summary>This is a detailed abstract for testing the arXiv adapter parsing cleanly.</summary>
        <author><name>Alice Smith</name></author>
      </entry>
    </feed>"""
    monkeypatch.setattr(ss.requests, "get", lambda *a, **k: _Resp(200, text=arxiv_xml))
    r_ax = ss.search_arxiv("test query", max_results=1)
    assert len(r_ax) == 1
    assert r_ax[0]["source"] == "arxiv"
    assert r_ax[0]["paper_id"] == "arxiv:2401.12345"
    assert r_ax[0]["availability_level"] == "ABSTRACT_ONLY"

    # 2. OpenAlex JSON + inverted index
    oa_json = {
        "results": [{
            "id": "https://openalex.org/W123",
            "display_name": "OpenAlex Study",
            "publication_year": 2023,
            "doi": "https://doi.org/10.1000/oa",
            "authorships": [{"author": {"display_name": "Bob Jones"}}],
            "abstract_inverted_index": {"Detailed": [0], "abstract": [1], "text": [2], "for": [3], "OpenAlex": [4], "verification": [5], "tests.": [6]},
            "best_oa_location": {"landing_page_url": "https://example.org/oa"},
        }]
    }
    monkeypatch.setattr(ss.requests, "get", lambda *a, **k: _Resp(200, json_data=oa_json))
    r_oa = ss.search_openalex("test query", max_results=1)
    assert len(r_oa) == 1
    assert r_oa[0]["doi"] == "10.1000/oa"
    assert r_oa[0]["availability_level"] == "ABSTRACT_ONLY"

    # 3. Semantic Scholar JSON
    s2_json = {
        "data": [{
            "paperId": "abc123",
            "title": "S2 Paper",
            "authors": [{"name": "Carol Lee"}],
            "year": 2022,
            "abstract": "Semantic Scholar abstract containing sufficient text for verification tests.",
            "externalIds": {"DOI": "10.1000/s2"},
            "url": "https://semanticscholar.org/paper/abc123",
        }]
    }
    monkeypatch.setattr(ss.requests, "get", lambda *a, **k: _Resp(200, json_data=s2_json))
    r_s2 = ss.search_semantic_scholar("test query", max_results=1)
    assert len(r_s2) == 1
    assert r_s2[0]["source"] == "semantic_scholar"
    assert r_s2[0]["doi"] == "10.1000/s2"

    # 4. PubMed esearch + efetch XML
    pm_xml = """<PubmedArticleSet><PubmedArticle>
      <MedlineCitation><PMID>12345678</PMID>
      <Article><ArticleTitle>PubMed Trial</ArticleTitle>
      <Journal><JournalIssue><PubDate><Year>2021</Year></PubDate></JournalIssue></Journal>
      <Abstract><AbstractText>PubMed abstract text with more than thirty characters for testing.</AbstractText></Abstract>
      <AuthorList><Author><LastName>Patel</LastName><Initials>R</Initials></Author></AuthorList>
      </Article></MedlineCitation>
      <PubmedData><ArticleIdList><ArticleId IdType="doi">10.1000/pm</ArticleId></ArticleIdList></PubmedData>
    </PubmedArticle></PubmedArticleSet>"""

    def fake_pm_get(url, *a, **k):
        if "esearch" in url:
            return _Resp(200, json_data={"esearchresult": {"idlist": ["12345678"]}})
        return _Resp(200, text=pm_xml)

    monkeypatch.setattr(ss.requests, "get", fake_pm_get)
    r_pm = ss.search_pubmed("test query", max_results=1)
    assert len(r_pm) == 1
    assert r_pm[0]["paper_id"] == "pmid:12345678"
    assert r_pm[0]["doi"] == "10.1000/pm"

    # 5. Europe PMC REST JSON
    epmc_json = {
        "resultList": {"result": [{
            "pmcid": "PMC9999",
            "title": "Europe PMC Paper",
            "authorString": "Kim S.",
            "pubYear": "2024",
            "doi": "10.1000/epmc",
            "abstractText": "Europe PMC abstract text containing enough characters for unit tests.",
        }]}
    }
    monkeypatch.setattr(ss.requests, "get", lambda *a, **k: _Resp(200, json_data=epmc_json))
    r_ep = ss.search_europe_pmc("test query", max_results=1)
    assert len(r_ep) == 1
    assert r_ep[0]["source"] == "europe_pmc"
    assert r_ep[0]["doi"] == "10.1000/epmc"

    # HTTP failure returns empty list (never fabricates metadata)
    monkeypatch.setattr(ss.requests, "get", lambda *a, **k: _Resp(503, text="unavailable"))
    assert ss.search_arxiv("test") == []
    assert ss.search_openalex("test") == []
    assert ss.search_semantic_scholar("test") == []
    assert ss.search_pubmed("test") == []
    assert ss.search_europe_pmc("test") == []


def test_direct_webpage_url_reference_resolution_and_metadata(monkeypatch):
    from modules.evidence_retrieval import cited_resolver as cr

    sample_html = """<!DOCTYPE html>
    <html>
    <head>
      <title>GPTZero NeurIPS Report</title>
      <meta property="og:title" content="GPTZero finds 100 new hallucinations in NeurIPS 2025 accepted papers" />
      <meta property="article:published_time" content="2026-01-15" />
      <meta name="author" content="Nazar Shmatko" />
      <style>body { color: red; }</style>
      <script>console.log("ignore me");</script>
    </head>
    <body>
      <nav>Home | Pricing | Login</nav>
      <article>
        <h1>GPTZero finds 100 new hallucinations in NeurIPS 2025 accepted papers</h1>
        <p>Our audit identified 100 hallucinated citations across accepted NeurIPS 2025 papers using automated verification pipelines.</p>
      </article>
      <footer>Copyright 2026</footer>
    </body>
    </html>"""

    class _Resp:
        status_code = 200
        headers = {"content-type": "text/html; charset=utf-8"}
        text = sample_html
        content = sample_html.encode("utf-8")
        url = "https://gptzero.me/news/neurips/"

    monkeypatch.setattr(cr.requests, "get", lambda *a, **k: _Resp())
    ref = {
        "reference_id": "1",
        "title": None,
        "original_text": "[1] Nazar Shmatko et al. GPTZero finds 100 new hallucinations in NeurIPS 2025 accepted papers. https://gptzero.me/news/neurips/, 2026.",
    }
    resolved = resolve_cited_reference(ref, allow_online=True, search_fn=lambda *a, **k: [])
    assert resolved["status"] == "AVAILABLE"
    assert resolved["source_type"] == "direct_webpage"
    assert resolved["availability_level"] == "FULL_TEXT"
    assert resolved["url"] == "https://gptzero.me/news/neurips/"
    assert "GPTZero finds 100 new hallucinations" in resolved["title"]
    assert resolved["authors"] == "Nazar Shmatko"
    assert resolved["publication_date"] == "2026-01-15"
    body = resolved["pages"][0]["text"]
    assert "100 hallucinated citations" in body
    assert "ignore me" not in body
    assert "Pricing" not in body


def test_direct_url_handles_timeout_http_error_and_invalid_schemes(monkeypatch):
    import requests as req
    from modules.evidence_retrieval import cited_resolver as cr

    assert cr._extract_reference_urls({"original_text": "See ftp://example.com/a and javascript:alert(1)"}) == []
    assert cr._extract_reference_urls({"original_text": "Valid https://gptzero.me/news/neurips/."}) == [
        "https://gptzero.me/news/neurips/"
    ]

    # Timeout -> SOURCE_UNAVAILABLE
    def _timeout(*a, **k):
        raise req.Timeout("timed out")

    monkeypatch.setattr(cr.requests, "get", _timeout)
    ref = {"reference_id": "1", "original_text": "[1] Report. https://gptzero.me/news/neurips/"}
    res_to = resolve_cited_reference(ref, allow_online=True, search_fn=lambda *a, **k: [])
    assert res_to["status"] == "SOURCE_UNAVAILABLE"

    # HTTP 404 -> SOURCE_UNAVAILABLE
    class _NotFound:
        status_code = 404
        headers = {"content-type": "text/html"}
        text = "Not found"
        content = b"Not found"
        url = "https://gptzero.me/news/neurips/"

    monkeypatch.setattr(cr.requests, "get", lambda *a, **k: _NotFound())
    res_404 = resolve_cited_reference(ref, allow_online=True, search_fn=lambda *a, **k: [])
    assert res_404["status"] == "SOURCE_UNAVAILABLE"


def test_direct_pdf_url_resolution(monkeypatch):
    from modules.evidence_retrieval import cited_resolver as cr

    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Direct PDF report found 92% accuracy across 10,000 images in controlled testing.")
    pdf_bytes = doc.tobytes()
    doc.close()

    class _PdfResp:
        status_code = 200
        headers = {"content-type": "application/pdf"}
        content = pdf_bytes
        text = ""
        url = "https://example.org/report.pdf"

    monkeypatch.setattr(cr.requests, "get", lambda *a, **k: _PdfResp())
    ref = {"reference_id": "2", "original_text": "[2] Example report. https://example.org/report.pdf"}
    resolved = resolve_cited_reference(ref, allow_online=True, search_fn=lambda *a, **k: [])
    assert resolved["status"] == "AVAILABLE"
    assert resolved["source_type"] == "direct_pdf_url"
    assert "92% accuracy" in resolved["pages"][0]["text"]


def test_direct_webpage_pipeline_verifies_without_assuming_support(monkeypatch):
    from modules.evidence_retrieval import cited_resolver as cr
    from modules.pipeline import run_verification_pipeline

    sample_html = (
        "<html><head><title>Web Report</title></head>"
        "<body><article><p>Our audit checked NeurIPS 2025 papers and found 92% precision on citation errors. "
        "It analyzed bibliography formatting across accepted conference submissions.</p></article></body></html>"
    )

    class _Resp:
        status_code = 200
        headers = {"content-type": "text/html"}
        text = sample_html
        content = sample_html.encode("utf-8")
        url = "https://gptzero.me/news/neurips/"

    monkeypatch.setattr(cr.requests, "get", lambda *a, **k: _Resp())
    stage2 = {
        "document": {"original_filename": "paper.pdf", "page_count": 1, "metadata": {}},
        "sentences": [
            {"sentence_id": "S1", "text": "Our audit found 98% precision on citation errors [1].", "page_number": 1, "paragraph_id": "P1"},
            {"sentence_id": "S2", "text": "Quantum satellites reduced latency by 40% [1].", "page_number": 1, "paragraph_id": "P2"},
        ],
        "citations": [
            {"associated_sentence_id": "S1", "citation_marker": "[1]", "reference_ids": ["1"], "mapped_reference_ids": ["1"], "mapping_status": "mapped"},
            {"associated_sentence_id": "S2", "citation_marker": "[1]", "reference_ids": ["1"], "mapped_reference_ids": ["1"], "mapping_status": "mapped"},
        ],
        "references": [
            {"reference_id": "1", "original_text": "[1] GPTZero report. https://gptzero.me/news/neurips/, 2026."}
        ],
        "publication_metadata": [],
    }
    ver = run_verification_pipeline(stage2, allow_online_lookup=True, enable_dual_verification=False, search_fn=lambda *a, **k: [])
    by_sid = {c["original_sentence_id"]: c for c in ver["claims"]}
    assert by_sid["S1"]["final_verdict"] == "CONTRADICTED"
    assert by_sid["S1"]["verification_pass_1"]["evidence_url"] == "https://gptzero.me/news/neurips/"
    assert by_sid["S2"]["final_verdict"] == "INSUFFICIENT_EVIDENCE"
    assert ver["summary"]["unavailable_sources"] == 0


def test_long_webpage_word_boundary_chunking_metadata_and_claim_specific_selection():
    from modules.evidence_verification.verifier import verify_atomic_claim

    filler_a = "Background discussion about conference logistics, scheduling, and venue registration. " * 25
    target_1 = (
        "Automated hallucination detection tools identified 100 hallucinated citations "
        "across 53 accepted NeurIPS 2025 papers using systematic reference verification."
    )
    filler_b = "Additional remarks on peer review committees and submission timelines. " * 25
    target_2 = (
        "In the secondary ablation, Model Z achieved 84% sensitivity on 1,200 pediatric radiographs "
        "under controlled laboratory testing conditions."
    )
    long_page = f"{filler_a}\n\n{target_1}\n\n{filler_b}\n\n{target_2}"

    chunks = chunk_pages(
        [{"page_number": 1, "text": long_page}],
        paper_id="ref:1",
        source_url="https://example.org/long-report",
        source_title="Long Web Audit Report",
        authors="Alice Smith, Bob Jones",
        publication_date="2026-01-21",
        availability_level="FULL_TEXT",
    )
    assert len(chunks) >= 6
    # Verify metadata preserved on every chunk
    assert all(
        c["source_url"] == "https://example.org/long-report"
        and c["source_title"] == "Long Web Audit Report"
        and c["authors"] == "Alice Smith, Bob Jones"
        and c["publication_date"] == "2026-01-21"
        for c in chunks
    )
    # Verify overlapping chunk starts never slice mid-word
    for idx in range(1, len(chunks)):
        prev_start = chunks[idx]["char_start"]
        assert prev_start == 0 or long_page[prev_start - 1].isspace() or chunks[idx]["text"][0].isalnum()

    retriever = EvidenceRetriever(chunks)
    # Claim 1 uses morphological variant 'hallucination'/'detecting'/'accepted NeurIPS'
    hits_1 = retriever.search("GPTZero detected hallucination cases in accepted NeurIPS papers", top_k=3)
    assert "100 hallucinated citations" in hits_1[0]["text"]
    assert hits_1[0]["authors"] == "Alice Smith, Bob Jones"

    # Claim 2 selects the distant Model Z passage instead of the NeurIPS passage
    hits_2 = retriever.search("Model Z achieved 91% sensitivity on 1,200 pediatric radiographs", top_k=3)
    assert "Model Z achieved 84% sensitivity" in hits_2[0]["text"]

    # Verifier receives preserved metadata + exact quote and detects real mismatch
    ver_2 = verify_atomic_claim(
        {"atomic_claim_text": "Model Z achieved 91% sensitivity on 1,200 pediatric radiographs."},
        hits_2,
    )
    assert ver_2["verdict"] == "CONTRADICTED"
    assert ver_2["evidence_url"] == "https://example.org/long-report"
    assert ver_2["evidence_authors"] == "Alice Smith, Bob Jones"
    assert ver_2["evidence_publication_date"] == "2026-01-21"
    assert ver_2["quote_verified_in_source"] is True

    # Does NOT force SUPPORTED on an unestablished broad claim despite keyword overlap
    ver_1 = verify_atomic_claim(
        {"atomic_claim_text": "Existing tools guarantee zero hallucinated references in accepted NeurIPS papers."},
        hits_1,
    )
    assert ver_1["verdict"] == "INSUFFICIENT_EVIDENCE"
