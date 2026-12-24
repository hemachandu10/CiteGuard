# CiteGuard — Implementation Plan

Maps every research requirement from `CiteGuard_DRC Review.pptx` and the master specification to concrete modules, changes, tests, and completion status.

**Branch:** `feat/complete-citeguard`
**Constraint:** ₹0 budget, 4 GB RAM, Windows, existing `.venv` (Python 3.15.3), preserve Stage 2 (`schema_version: "1.2"`) and Stage 3A (`schema_version: "3A.1"`).

| # | Requirement / Feature | Module(s) | Status |
|---|---|---|---|
| 1 | Bugfixes in existing Stage 3A LLM service | `modules/claim_identification/llm_service.py` | **Done & tested** |
| 2 | Centralized free-tier AI Provider Manager & automatic fallback | `modules/llm_provider/` | **Done & unit-tested (mocked)** |
| 3 | Safe `.env.example`, `.gitignore`, `config/settings.py` | `.env.example`, `.gitignore`, `config/settings.py` | **Done** |
| 4 | Post-decomposition individual claim classification | `modules/claim_decomposition/classifier.py` | **Done & tested** |
| 5 | Atomic claim–citation attribution (Contribution 2) | `modules/claim_decomposition/attribution.py` | **Done & tested** |
| 6 | Offline-capable atomic decomposition wrapper | `modules/claim_decomposition/decomposer.py` | **Done & tested** |
| 7 | Page-aware overlapping chunking | `modules/evidence_retrieval/chunker.py` | **Done & tested** |
| 8 | Lightweight BM25+TF-IDF retriever + optional ST/FAISS hook | `modules/evidence_retrieval/retriever.py` | **Done & tested** |
| 9 | Multi-source scholarly adapters (5 official APIs) | `modules/evidence_retrieval/scholarly_sources.py` | **Done & unit-tested (mocked)** |
| 10 | Exact cited-paper resolver & local PDF support | `modules/evidence_retrieval/cited_resolver.py` | **Done & unit-tested (mocked)** |
| 11 | Verdict, status & 11-category mismatch taxonomy (Slide 6) | `modules/mismatch_detection/taxonomy.py` | **Done & tested** |
| 12 | Scientific attribute extraction & alignment (Contribution 1) | `modules/mismatch_detection/{attribute_extractor,attribute_aligner}.py` | **Done & tested** |
| 13 | Modular NLI adapter (transparent lexical default + optional neural) | `modules/evidence_verification/nli_adapter.py` | **Done & tested** |
| 14 | Evidence-grounded atomic verifier + quote span check | `modules/evidence_verification/verifier.py` | **Done & tested** |
| 15 | Selective dual verification (Contribution 3) | `modules/evidence_verification/dual_verification.py` | **Done & tested** |
| 16 | Citation-level aggregation | `modules/evidence_verification/aggregator.py` | **Done & tested** |
| 17 | End-to-end verification pipeline (`schema_version: "2.0"`) | `modules/pipeline.py` | **Done & tested** |
| 18 | Consolidated report generator (JSON, Markdown, HTML, PDF) | `modules/report_generation/reporter.py` | **Done & tested** |
| 19 | Synthetic pilot benchmarks (Contribution 4) | `data/benchmarks/*.json` | **Done & evaluated** |
| 20 | Metrics, baselines, ablations & CLI runner | `modules/evaluation/{metrics,baselines,run_evaluation}.py` | **Done & evaluated** |
| 21 | Enhanced Streamlit UI | `app.py` | **Done & smoke-tested** |
| 22 | Research & handoff documentation | `ARCHITECTURE.md`, `METHODOLOGY.md`, `EVALUATION.md`, `LIMITATIONS.md`, `README.md`, `PROJECT_PROGRESS.md` | **Done** |
