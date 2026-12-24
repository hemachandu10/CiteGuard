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
