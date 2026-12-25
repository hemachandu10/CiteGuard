"""Page-aware overlapping passage chunker preserving full source provenance."""

from __future__ import annotations

import re
from typing import Any


def chunk_text(
    text: str,
    *,
    paper_id: str,
    page_number: int | None = None,
    chunk_size: int = 900,
    overlap: int = 180,
    doi: str | None = None,
    source_url: str | None = None,
    source_title: str | None = None,
    authors: str | None = None,
    publication_date: str | None = None,
    availability_level: str = "FULL_TEXT",
) -> list[dict[str, Any]]:
    """Split text into overlapping character-window chunks respecting word boundaries."""
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if not clean:
        return []
    if chunk_size < 100:
        chunk_size = 100
    overlap = max(0, min(overlap, chunk_size // 2))
    step = max(50, chunk_size - overlap)

    chunks: list[dict[str, Any]] = []
    start = 0
    idx = 1
    n = len(clean)
    while start < n:
        end = min(n, start + chunk_size)
        # Snap end back to a whitespace or sentence boundary when possible.
        if end < n:
            boundary = clean.rfind(". ", start + chunk_size // 2, end)
            if boundary != -1:
                end = boundary + 1
            else:
                ws = clean.rfind(" ", start + chunk_size // 2, end)
                if ws != -1:
                    end = ws
        snippet = clean[start:end].strip()
        if snippet:
            page_tag = f"P{page_number}" if page_number is not None else "P0"
            chunks.append(
                {
                    "chunk_id": f"{paper_id}:{page_tag}:C{idx:04d}",
                    "paper_id": paper_id,
                    "page_number": page_number,
                    "char_start": start,
                    "char_end": end,
                    "text": snippet,
                    "doi": doi,
                    "source_url": source_url,
                    "source_title": source_title,
                    "authors": authors,
                    "publication_date": publication_date,
                    "availability_level": availability_level,
                }
            )
            idx += 1
        if end >= n:
            break
        next_start = max(start + 50, end - overlap)
        # Snap start forward to a whitespace boundary so overlapping chunks
        # never slice mid-word (which breaks BM25/TF-IDF token matching).
        if next_start < n and not clean[next_start - 1].isspace():
            ws_after = clean.find(" ", next_start, end)
            if ws_after != -1:
                next_start = ws_after + 1
        start = next_start
    return chunks


def chunk_pages(
    pages: list[dict[str, Any]],
    *,
    paper_id: str,
    chunk_size: int = 900,
    overlap: int = 180,
    doi: str | None = None,
    source_url: str | None = None,
    source_title: str | None = None,
    authors: str | None = None,
    publication_date: str | None = None,
    availability_level: str = "FULL_TEXT",
) -> list[dict[str, Any]]:
    """Chunk a list of {page_number, text} records while retaining exact page numbers."""
    all_chunks: list[dict[str, Any]] = []
    for page in pages:
        page_num = page.get("page_number")
        page_text = page.get("text") or page.get("cleaned_text") or page.get("original_text") or ""
        all_chunks.extend(
            chunk_text(
                page_text,
                paper_id=paper_id,
                page_number=page_num,
                chunk_size=chunk_size,
                overlap=overlap,
                doi=doi,
                source_url=source_url,
                source_title=source_title,
                authors=authors,
                publication_date=publication_date,
                availability_level=availability_level,
            )
        )
    return all_chunks
