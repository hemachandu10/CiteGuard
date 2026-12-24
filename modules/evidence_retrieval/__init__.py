"""Stage 4 & 5: Cited-paper resolution, 5-source scholarly search, chunking, and retrieval."""

from modules.evidence_retrieval.chunker import chunk_pages, chunk_text
from modules.evidence_retrieval.cited_resolver import resolve_cited_reference
from modules.evidence_retrieval.retriever import (
    EvidenceRetriever,
    retrieve_evidence_for_claim,
)
from modules.evidence_retrieval.scholarly_sources import (
    SCHOLARLY_SOURCES,
    search_arxiv,
    search_europe_pmc,
    search_multi_source,
    search_openalex,
    search_pubmed,
    search_semantic_scholar,
    title_matches,
)

__all__ = [
    "EvidenceRetriever",
    "SCHOLARLY_SOURCES",
    "chunk_pages",
    "chunk_text",
    "resolve_cited_reference",
    "retrieve_evidence_for_claim",
    "search_arxiv",
    "search_europe_pmc",
    "search_multi_source",
    "search_openalex",
    "search_pubmed",
    "search_semantic_scholar",
    "title_matches",
]
