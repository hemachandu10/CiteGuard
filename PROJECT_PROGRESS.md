# CiteGuard — Project Progress & Agent Handoff

**Last updated:** 2026-12-24
**Active branch:** `feat/complete-citeguard` (branched from `main` @ `fc7cccd`)
**Next AI coding agent instructions:** Read `PROJECT_AUDIT.md`, `IMPLEMENTATION_PLAN.md`, this file, and `ARCHITECTURE.md`. Check `git status` and actual source files, then run `.\.venv\Scripts\python.exe -m pytest -q` from `CiteGuard_Main`.

---

## 1. Project Objective

Complete **CiteGuard: An Evidence-Aware Framework for Fine-Grained Scientific Claim Verification and Citation Misrepresentation Detection** under ₹0 budget, 4 GB RAM, Windows, existing `.venv` (Python 3.15.3), and Streamlit.

## 2. Authoritative Paths

- **Main repository (editable):** `c:\Users\Dell\CiteGuard_Workspace\CiteGuard_Main`
- **Reference repository (READ-ONLY, NO LICENSE):** `c:\Users\Dell\CiteGuard_Workspace\HallucinationNerd_Reference\HallucinationNerd`
- **Research review PPT:** `c:\Users\Dell\CiteGuard_Workspace\CiteGuard_DRC Review.pptx`

## 3. PPT Methodology Implemented

All pipeline stages from Slide 4, the worked example from Slide 5, all 11 mismatch categories from Slide 6, the 5 scholarly sources from Slide 7, and the synthetic pilot evaluation plan from Slide 9 are implemented inside `CiteGuard_Main` without breaking Stage 2 (`schema_version: "1.2"`) or Stage 3A (`schema_version: "3A.1"`).

## 4. Completed Features

- [x] Full audit of `CiteGuard_Main`, `HallucinationNerd_Reference` (confirmed NO LICENSE file), and all 11 slides of `CiteGuard_DRC Review.pptx` (including image-only Slide 6)
- [x] Bugfixes in `modules/claim_identification/llm_service.py` (`recovered_temporary_errors` init/increment, safe `retry-after` parsing)
- [x] Centralized free-tier-safe multi-provider LLM fallback (`modules/llm_provider/`) with OpenRouter (`:free` enforced), Groq SDK, Google AI Studio REST, generic OpenAI-compatible adapters, quota cooldowns, secret redaction, persistent caching, and health check
- [x] Stage 3B atomic decomposition wrapper, **Contribution 2** atomic claim–citation attribution, and post-decomposition individual classifier (`modules/claim_decomposition/`)
- [x] Page-aware overlapping chunker, pure-Python BM25+TF-IDF retriever (optional ST/FAISS hook), 5 scholarly API adapters (arXiv, OpenAlex, Semantic Scholar, PubMed, Europe PMC), and exact cited-paper resolver (`modules/evidence_retrieval/`)
- [x] Verdict/status/11-category mismatch taxonomy + **Contribution 1** 11-attribute scientific extractor, aligner, and grounded correction generator (`modules/mismatch_detection/`)
- [x] Modular NLI adapter (honest `lexical_heuristic_nli` default + optional neural NLI), quote-verified atomic verifier, **Contribution 3** selective dual verification preserving both passes, and citation-level aggregator (`modules/evidence_verification/`)
- [x] End-to-end verification pipeline (`modules/pipeline.py`, additive `schema_version: "2.0"`)
- [x] Consolidated downloadable reports in JSON, Markdown, HTML, and PDF (`modules/report_generation/reporter.py`)
- [x] **Contribution 4** synthetic pilot benchmarks (`data/benchmarks/`) + metrics, baselines, ablations & CLI runner (`modules/evaluation/`)
- [x] Enhanced Streamlit UI (`app.py`) preserving all Stage 2 metrics/tabs/tests and adding verification dashboard, claim details, dual-verification view, citation aggregation, provider health check, benchmark runner, and 4-format report downloads
- [x] Full research & handoff documentation (`PROJECT_AUDIT.md`, `IMPLEMENTATION_PLAN.md`, `PROJECT_PROGRESS.md`, `ARCHITECTURE.md`, `METHODOLOGY.md`, `EVALUATION.md`, `LIMITATIONS.md`, `README.md`, `.env.example`)

## 5. Partially Completed / Optional Features

- Live API calls against OpenRouter / Groq / Google AI Studio and the 5 scholarly APIs have been unit-tested with mocks only (no `.env` keys present in workspace).
- Optional neural NLI (`CITEGUARD_NLI_ENABLED=1`) and dense retrieval (`CITEGUARD_DENSE_RETRIEVAL=1`) hooks exist but are disabled by default for 4 GB RAM compatibility.

## 6. Pending / Future Work

- Add free-tier API keys to local `.env` and run live provider health check + live end-to-end manuscript test.
- Download and evaluate real SciFact (1,409 claims) dataset + `direct_llm_baseline` with a live free model.
- Restore `paper 1.pdf`, `paper 2.pdf`, `paper 3.pdf` into `data/uploads/` (gitignored) so the 6 Stage 2 sample-PDF tests run.
- Add human-reviewed real scientific mismatch pairs to complement the synthetic pilots.

## 7. Files Created / Modified

**Created:**
- `PROJECT_AUDIT.md`, `IMPLEMENTATION_PLAN.md`, `PROJECT_PROGRESS.md`, `ARCHITECTURE.md`, `METHODOLOGY.md`, `EVALUATION.md`, `LIMITATIONS.md`
- `modules/llm_provider/` (`__init__.py`, `model_config.py`, `quota_manager.py`, `response_parser.py`, `provider_manager.py`, `llm_client.py`, `providers/{__init__,openai_compat,openrouter,groq,google}.py`)
- `modules/claim_decomposition/` (`decomposer.py`, `attribution.py`, `classifier.py`)
- `modules/evidence_retrieval/` (`chunker.py`, `retriever.py`, `scholarly_sources.py`, `cited_resolver.py`)
- `modules/mismatch_detection/` (`taxonomy.py`, `attribute_extractor.py`, `attribute_aligner.py`)
- `modules/evidence_verification/` (`nli_adapter.py`, `verifier.py`, `dual_verification.py`, `aggregator.py`)
- `modules/pipeline.py`
- `modules/report_generation/reporter.py`
- `modules/evaluation/` (`__init__.py`, `metrics.py`, `baselines.py`, `run_evaluation.py`)
- `data/benchmarks/` (`claim_classification_pilot.json`, `mismatch_benchmark_pilot.json`)
- `data/evaluation/latest_evaluation.json`
- `tests/` (`test_provider_manager.py`, `test_claim_decomposition.py`, `test_evidence_retrieval.py`, `test_attribute_alignment.py`, `test_verification_pipeline.py`, `test_evaluation.py`, `test_report_generation.py`)

**Modified:**
- `modules/claim_identification/llm_service.py`
- `modules/claim_decomposition/__init__.py`, `modules/evidence_retrieval/__init__.py`, `modules/mismatch_detection/__init__.py`, `modules/evidence_verification/__init__.py`, `modules/report_generation/__init__.py`
- `config/settings.py`, `.env.example`, `.gitignore`, `app.py`, `README.md`

## 8. Commands & Environment

- Run tests: `Push-Location "c:\Users\Dell\CiteGuard_Workspace\CiteGuard_Main"; .\.venv\Scripts\python.exe -m pytest -q`
- Run app: `.\.venv\Scripts\python.exe -m streamlit run app.py`
- Run evaluation: `.\.venv\Scripts\python.exe modules/evaluation/run_evaluation.py`
- Current inference provider/model: `none` (offline deterministic mode active until user creates `.env` from `.env.example`).
- Checkpoint/cache dirs: `data/checkpoints/`, `data/cache/`, `data/reference_pdfs/`, `data/evaluation/`.

## 9. Final Research Validation & Reproducibility Results (2026-12-24)

- **Full pytest suite (`CiteGuard_Main`):** **126 passed, 0 failed, 13 skipped, 1 warning** in 11.50s (exit code 0).
  - 13 skipped = 6 opt-in live tests (`tests/test_live_integrations.py`) + 1 opt-in live LLM test + 6 optional gitignored sample PDFs (`paper 1–3.pdf`).
- **Citation extraction root-cause fix (`2612.14537v1_d2e89868.pdf`):**
  - Root cause: `doi:10.18653/...` at end of Ref `[4]` triggered `journal_publication_details` continuation over Refs `[5]`–`[16]`; inline merged refs (`...2023. [19]...`) were unsplit; lettered Appendix A (`A Retrieval Depth Ablation`) bled table numbers into references.
  - Result: **10/30 mapped (20 unresolved) → 31/31 mapped (0 unresolved)** across clean 27 references.
  - Added reproducible synthetic PDF fixtures in `tests/test_synthetic_fixtures.py` (no personal PDFs required).
- **Official SciFact real-dataset evaluation (`modules/evaluation/run_scifact.py`, offline):**
  - Archive SHA-256: `11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be` (`data/benchmarks/scifact/` gitignored).
  - Retrieval over all 5,183 abstracts (188 gold-doc dev claims): **Recall@1 `0.6871`, Recall@5 `0.8586`, Recall@10 `0.9253`**.
  - Verdict verification on all 300 dev claims (`NOINFO` → `INSUFFICIENT_EVIDENCE`, never `CONTRADICTED`):
    - `oracle_lexical_nli`: Acc `0.3933`, Macro-F1 `0.2989`
    - `oracle_citeguard_attribute_alignment`: Acc `0.3967`, Macro-F1 `0.3625`
    - `retrieved_top1_citeguard`: Acc `0.4833`, Macro-F1 `0.4692` (`SUPPORTED` F1 `0.4749`, `CONTRADICTED` F1 `0.3462`, `NOINFO` F1 `0.5867`)
- **Opt-in live integration suite:** Added `tests/test_live_integrations.py` (disabled by default via env flags `CITEGUARD_LIVE_SCHOLARLY_TEST=1` and `CITEGUARD_LIVE_LLM_TEST=1`).
- **Reproducible end-to-end demo:** Added `scripts/run_demo.py`, generating `synthetic_demo.{json,md,html,pdf}` and `real_pdf_offline_summary.md` under `data/evaluation/demo_output/`.
- **Secrets & Git hygiene:** Zero real secrets found (only fake test strings in `tests/test_provider_manager.py`). Two legacy checkpoints tracked in `fc7cccd` contain no secrets; new checkpoints and all `*.pdf` + `data/benchmarks/scifact/` are ignored by `.gitignore`.

## 10. Exact Next Task

**Do not commit yet** — awaiting user review of final validation results. After review:
1. Commit milestone on branch `feat/complete-citeguard`.
2. Optionally add free-tier API keys to `.env` and run `CITEGUARD_LIVE_LLM_TEST=1` / `CITEGUARD_LIVE_SCHOLARLY_TEST=1` + `direct_llm_baseline` on SciFact `claims_dev.jsonl`.
