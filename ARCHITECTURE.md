# CiteGuard — System Architecture

## Layered Overview

```mermaid
flowchart TD
    UI["Presentation Layer (app.py - Streamlit)"] --> P["Orchestration Pipeline (modules/pipeline.py)"]
    P --> S2["Stage 2: PDF & Citation Extraction<br/>(modules/pdf_processing, modules/citation_extraction)"]
    P --> S3A["Stage 3A: LLM Claim ID & Decomposition<br/>(modules/claim_identification)"]
    P --> S3B["Stage 3B: Offline Decomposer, Attribution & Classifier<br/>(modules/claim_decomposition)"]
    S3B -->|CITED_FACTUAL| R1["Exact Cited-Paper Resolver<br/>(cited_resolver.py)"]
    S3B -->|UNCITED_FACTUAL| R2["5-Source Scholarly Search<br/>(scholarly_sources.py)"]
    S3B -->|NON_FACTUAL| EX["Excluded (No Retrieval/LLM)"]
    R1 --> CH["Chunker + BM25/TF-IDF Retriever<br/>(chunker.py, retriever.py)"]
    R2 --> CH
    CH --> V["Verification Engine<br/>(nli_adapter.py + attribute_aligner.py + verifier.py)"]
    V -->|Disputed/Uncertain Cited| DV["Selective Dual Verification<br/>(dual_verification.py)"]
    V --> AGG["Citation-Level Aggregator<br/>(aggregator.py)"]
    DV --> AGG
    AGG --> REP["Report Generator<br/>(JSON / Markdown / HTML / PDF)"]
    S3A --> LLM["Centralized Free-Tier ProviderManager<br/>(modules/llm_provider/)"]
    S3B --> LLM
    V --> LLM
    DV --> LLM
```

## Module Map

| Package / File | Responsibility |
|---|---|
| `modules/pdf_processing/` | PyMuPDF validation, layout/metadata segmentation, collision-safe storage (`schema_version: "1.2"`). |
| `modules/citation_extraction/` | Bibliography extraction, numbered/author-year citation detection & mapping. |
| `modules/claim_identification/` | Stage 3A opt-in LLM claim identification, decomposition, batching & checkpoints (`schema_version: "3A.1"`). |
| `modules/llm_provider/` | Free-tier-safe multi-provider abstraction (`openrouter`, `groq`, `google`, `openai-compatible`), quota cooldowns, response parser/redactor, persistent cache, health check. |
| `modules/claim_decomposition/` | Offline clause decomposer, **Contribution 2** atomic claim–citation attribution, post-decomposition classifier (`CITED_FACTUAL`, `UNCITED_FACTUAL`, `NON_FACTUAL`, `CLASSIFICATION_UNCERTAIN`). |
| `modules/evidence_retrieval/` | Page-aware overlapping chunker, pure-Python BM25+TF-IDF retriever (optional ST/FAISS hook), 5 official-API scholarly adapters (arXiv, OpenAlex, Semantic Scholar, PubMed, Europe PMC), exact cited-paper resolver. |
| `modules/mismatch_detection/` | Verdict/status/11-category mismatch taxonomy (Slide 6 + OTHER), **Contribution 1** 11-attribute scientific extractor & aligner, grounded correction generator. |
| `modules/evidence_verification/` | Modular NLI adapter (transparent lexical default + optional neural NLI), quote-verified atomic verifier, **Contribution 3** selective dual verification, citation-level aggregator. |
| `modules/pipeline.py` | End-to-end orchestrator attaching additive `verification` (`schema_version: "2.0"`). |
| `modules/report_generation/` | JSON, Markdown, self-contained HTML, and PyMuPDF PDF report exporters. |
| `modules/evaluation/` | **Contribution 4** metrics, baseline/ablation runners, and CLI evaluation script. |
| `data/benchmarks/` | Clearly labeled synthetic pilot datasets (30 classification statements + 36 mismatch pairs). |

## JSON Schema Evolution (Additive & Backward-Compatible)

- `schema_version: "1.2"` — Stage 2 manuscript, pages, segments, publication_metadata, uncertain_segments, paragraphs, sentences, citations, references, mappings, warnings.
- `claim_processing` (`schema_version: "3A.1"`) — Optional Stage 3A LLM identification & decomposition results.
- `verification` (`schema_version: "2.0"`) — Optional Stages 3B–8 summary, classified/attributed/verified atomic claims, dual verification passes, citation-level aggregations, and warnings.

## Reference Attribution

No source code was copied from `HallucinationNerd_Reference` (no LICENSE file present). High-level architectural concepts independently re-implemented in CiteGuard are documented in `PROJECT_AUDIT.md`.
