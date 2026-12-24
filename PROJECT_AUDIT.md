# CiteGuard — Project Audit

**Audit date:** 2026-12-24
**Auditor:** Antigravity (working on branch `feat/complete-citeguard`, branched from `main` @ `fc7cccd`)
**Workspace root:** `c:\Users\Dell\CiteGuard_Workspace`

---

## 1. Authoritative Resources Confirmed

| Resource | Path | Status |
|---|---|---|
| Main repository (`CiteGuard_Main`) | `c:\Users\Dell\CiteGuard_Workspace\CiteGuard_Main` | Accessible, writable, Git clean on `main` @ `fc7cccd` |
| Reference repository (`HallucinationNerd_Reference`) | `c:\Users\Dell\CiteGuard_Workspace\HallucinationNerd_Reference\HallucinationNerd` | Accessible, **read-only** (note nested folder structure) |
| Research review presentation | `c:\Users\Dell\CiteGuard_Workspace\CiteGuard_DRC Review.pptx` | Accessible, 11 slides (Slide 6 is image-based; inspected visually) |

---

## 2. Environment & Hardware Check

- **OS:** Windows (PowerShell 5.1)
- **Virtual environment:** `CiteGuard_Main\.venv` (reused — no second venv created)
- **Python version:** `3.15.3`
- **Hardware constraint:** 4 GB RAM, ₹0 budget, unlimited mobile data
- **Installed key packages:**
  - `streamlit==1.69.0`, `pymupdf==1.28.2`, `pytest==9.2.0`, `python-dotenv==1.2.4`, `groq==1.7.0`
  - `requests==2.34.2`, `httpx==0.29.0`, `numpy==2.5.5`, `pandas==3.1.2`, `pydantic==2.14.4`, `jsonschema==4.26.0`, `Jinja2==3.1.6`
- **Heavy ML packages NOT installed (and intentionally avoided as hard deps on 4 GB RAM / Python 3.15):**
  - `torch`, `transformers`, `sentence-transformers`, `faiss-cpu`, `scikit-learn`

**Dependency Risk:** Installing PyTorch + Transformers + FAISS on a 4 GB RAM Windows laptop running Python 3.15.3 carries high OOM and wheel-compatibility risks. Mitigation: implement lightweight pure-Python BM25/TF-IDF retrieval and deterministic lexical NLI heuristics as the default working engine, with clean optional adapter hooks for `sentence-transformers`/`faiss` and HuggingFace NLI models when hardware allows.

---

## 3. Existing Main Repository Architecture (`CiteGuard_Main`)

| Path | Status | Notes |
|---|---|---|
| `app.py` | Working (Stage 2 + Stage 3A) | 625 lines. Streamlit upload, 5 result tabs, Stage 3A LLM setup expander, previous-result loader, JSON download. |
| `config/settings.py` | Working | Loads `.env`, defines `DATA_DIR`, `UPLOADS_DIR`, `PROCESSED_DIR`, `CHECKPOINT_DIR`, `LLM_PROVIDER`, `LLM_MODEL`. |
| `utils/logger.py` | Working | Simple console logger factory. |
| `modules/pdf_processing/processor.py` | Working (Stage 2) | PyMuPDF validation, metadata, page text, blocks, coordinates, typography, segment classification. |
| `modules/pdf_processing/pipeline.py` | Working (Stage 2) | Produces `schema_version: "1.2"` JSON. |
| `modules/pdf_processing/storage.py` | Working (Stage 2) | Collision-safe local storage for PDFs and JSON. |
| `modules/citation_extraction/extractor.py` | Working (Stage 2) | Bibliography parsing, sentence splitting, numbered/author-year citations, mapping, false-positive separation. |
| `modules/claim_identification/llm_service.py` | Working w/ bugs | `OpenAICompatibleClient` and `GroqSDKClient`. No multi-provider fallback, no OpenRouter/Google adapters, no persistent cache. |
| `modules/claim_identification/checkpoint.py` | Working (Stage 3A) | Content-hash keyed Stage 3A batch checkpointing + legacy migration. |
| `modules/claim_identification/claim_processor.py` | Working (Stage 3A) | Rule-based metadata filter, LLM factual identification (`externally_verifiable`/`study_specific`), atomic decomposition, checkpointing. Produces `claim_processing` (`schema_version: "3A.1"`). |
| `modules/claim_decomposition/__init__.py` | **Placeholder only** (118 bytes) | No individual cited/uncited/non-factual classifier or atomic claim–citation attribution module. |
| `modules/evidence_retrieval/__init__.py` | **Placeholder only** (58 bytes) | No chunking, retrieval, local PDF lookup, cited-paper resolver, or scholarly API adapters. |
| `modules/evidence_verification/__init__.py` | **Placeholder only** (61 bytes) | No NLI adapter, verifier, dual verification, or citation-level aggregator. |
| `modules/mismatch_detection/__init__.py` | **Placeholder only** (65 bytes) | No taxonomy, scientific attribute extractor, attribute aligner, or correction generator. |
| `modules/report_generation/__init__.py` | **Placeholder only** (69 bytes) | No Markdown/HTML/PDF consolidated report builder. |
| `modules/evaluation/` | **Missing** | No benchmark datasets, baselines, metrics, or ablation runners. |
| `modules/llm_provider/` | **Missing** | No centralized provider manager, free-tier guard, quota manager, or multi-provider fallback. |
| `data/uploads/` | 1 PDF | `2612.14537v1_d2e89868.pdf` (862 KB). Note: `paper 1.pdf`, `paper 2.pdf`, `paper 3.pdf` referenced in tests are **absent** (gitignored). |
| `data/processed/` | 1 JSON | `2612.14537v1_2fe0e917.json` (507 KB, schema 1.2, 13 pages, 264 sentences, 30 citations, 38 references, no `claim_processing`). |
| `data/checkpoints/` | 2 JSON | Tracked in Git initial commit (`stage3a_c3dc81...json`, `stage3a_f2fa3b...json`). Preserved untouched. |

### Baseline Test Suite Run

Command: `.\.venv\Scripts\python.exe -m pytest -q` (run from `CiteGuard_Main`)
Result: **62 passed, 1 skipped, 6 failed** (10.42s)
- **All 6 failures** are `FileNotFoundError` for `data/uploads/paper 1.pdf`, `paper 2.pdf`, and `paper 3.pdf` (not included in the repo clone).
- **1 skipped**: `test_real_openai_compatible_model_integration` (requires `CITEGUARD_REAL_LLM_TEST=1`).
- **1 deprecation warning**: PyMuPDF `typing.ByteString` under Python 3.15.

### Existing Bugs Found in `CiteGuard_Main`

1. **`GroqSDKClient.recovered_temporary_errors` not initialized (`llm_service.py`):** `__init__` never sets `self.recovered_temporary_errors = 0`, so recovering from an HTTP 429 causes `AttributeError: 'GroqSDKClient' object has no attribute 'recovered_temporary_errors'`.
2. **`OpenAICompatibleClient.recovered_temporary_errors` never incremented (`llm_service.py`):** `recovered_for_request` is declared but never updated or applied after retry recovery.
3. **No `retry-after` safe parsing in `GroqSDKClient`:** `float(...)` can raise `ValueError` if server sends an HTTP-date string instead of seconds.
4. **No HTTP 401/403/5xx classification differentiation** in `OpenAICompatibleClient`.
5. **`.gitignore` omits `data/checkpoints/*`**, so newly generated checkpoints could accidentally be committed.

---

## 4. Reference Repository Audit (`HallucinationNerd_Reference`)

### License Check (Critical)

- **No `LICENSE` file exists** in `HallucinationNerd_Reference/HallucinationNerd`.
- Under copyright law, absent a license, **all rights are reserved**.
- **Action taken:** `HallucinationNerd_Reference` is treated as strictly read-only. **No source code is copied verbatim.** Only high-level, publicly documented algorithmic concepts are studied and independently re-implemented in CiteGuard's own architecture with proper attribution in documentation.

### Useful Concepts Studied (Not Claimed as CiteGuard Novelty)

| Concept from HallucinationNerd | Where Used / Adapted in CiteGuard | Attribution Note |
|---|---|---|
| Per-reference verification (avoiding concatenating all cited sources into one prompt) | `modules/evidence_verification/verifier.py` | Adapted conceptual design |
| Title-overlap relevance guard before accepting API search hits | `modules/evidence_retrieval/scholarly_sources.py` | Adapted conceptual design |
| Overlapping window chunking with head/tail anchors | `modules/evidence_retrieval/chunker.py` | Adapted & upgraded to page-aware BM25/TF-IDF |
| OpenAlex / arXiv / PubMed / Semantic Scholar backup lookup for uncited claims | `modules/evidence_retrieval/scholarly_sources.py` | Independently implemented with Europe PMC added |
| Exact + normalized-whitespace evidence quote span verification | `modules/evidence_verification/verifier.py` | Adapted conceptual design |
| Optional NLI pre-filter gate (disabled by default to keep lightweight footprint) | `modules/evidence_verification/nli_adapter.py` | Adapted pattern with transparent lexical heuristic fallback |
| Failure-free caching (never cache `None` transient API failures) | `modules/evidence_retrieval/cited_resolver.py` | Adapted engineering practice |
| Never count inaccessible sources as hallucinations/contradictions | All verification & evaluation modules | Shared methodological principle |

### Key Limitations of Reference Repository (Addressed by CiteGuard)

- Tied to paid `OPENAI_API_KEY` (`gpt-4o`) with no free-tier fallback or provider abstraction.
- No scientific attribute-level alignment (no structured comparison of numbers, sample sizes, populations, interventions, outcomes, causal strength, temporal scope, experimental conditions, direction, or missing context).
- No fine-grained 11-category mismatch taxonomy.
- No atomic claim-to-citation attribution scoping (extracts clause before marker in `arxiv_extractor.py`, not decomposed atomic claims mapped to specific markers).
- No selective dual verification preserving both passes and tracking agreement/disagreement.
- No non-factual claim exclusion stage post-decomposition.
- No downloadable consolidated manuscript audit report (JSON/Markdown/HTML/PDF).
- No fine-grained mismatch benchmark.

---

## 5. Research Review Presentation Analysis (`CiteGuard_DRC Review.pptx`)

All 11 slides inspected (Slide 6 viewed as rendered image):

- **Slide 1:** Title, team (B.Pravallika, B.Hema Chandu, D.Sai sindhu, B.Shyam), guide (Mrs. A. Priyanka Devi), Vignan's Institute of Information Technology.
- **Slide 2:** Problem statement & objectives — manuscript evidential integrity pre-submission.
- **Slide 3:** **Four proposed contributions:**
  1. Scientific attribute alignment (primary methodological contribution)
  2. Atomic claim–citation attribution (supporting methodology)
  3. Dual verification for disputed cited claims (proposed methodological contribution)
  4. Fine-grained mismatch benchmark (experimental contribution)
- **Slide 4:** End-to-end pipeline: Manuscript PDF → Extract text & citations → Identify claims & filter → Atomic claim decomposition → Individual claim classification (**cited factual / uncited factual / non-factual excluded**) → Exact referenced papers vs Multi-source scholarly search → Semantic evidence retrieval → Verification engine (NLI + scientific attribute alignment) → Atomic verdicts → Citation-level aggregation → Selective dual verification for disputed cited claims (retain both verdicts) → Evidence/mismatches/explanations/corrections → Consolidated report.
- **Slide 5:** Worked illustrative example (`Model X achieved 98% accuracy on 10,000 images and performed effectively across all skin tones [12]`).
- **Slide 6 (image-only table):** **Exact 11 mismatch categories:**
  1. Numerical mismatch (`98%` vs `92%`)
  2. Population mismatch (`Children` vs `Adults`)
  3. Sample-size mismatch (`10,000 participants` vs `1,000 participants`)
  4. Causal mismatch / overstatement (`X causes Y` vs `X is associated with Y`)
  5. Outcome mismatch (`Improved survival` vs `Reduced symptoms`)
  6. Intervention mismatch (`Drug A` vs `Drug B`)
  7. Scope mismatch (`All skin types` vs `One specific skin type`)
  8. Temporal mismatch (`Long-term` vs `Short-term`)
  9. Experimental condition mismatch (`Real-world testing` vs `Laboratory testing`)
  10. Directional mismatch (`Increases performance` vs `Decreases performance`)
  11. Missing context (`Treatment is effective` vs `Effective only at a specific dosage`)
- **Slide 7:** Datasets (3 sample PDFs, SciFact 1,409 claims, 30 synthetic classification pilot statements, 30 synthetic mismatch pairs) & 5 scholarly sources (Semantic Scholar, OpenAlex, PubMed, arXiv, Europe PMC).
- **Slide 8:** EDA numbers for SciFact (1,409 claims, 1,259 labelled pairs: 40.3% Support, 21.0% Contradict, 38.6% No annotated evidence; 91.0% single-doc; 93.4% single-sentence rationales) and PDF sentence counts (709, 532, 736).
- **Slide 9:** Custom pilot distributions:
  - Classification: 10 cited factual, 10 uncited factual, 10 non-factual (30 synthetic).
  - Mismatch: 10 Supported, 5 Numerical, 4 Population, 4 Causal, 3 Scope, 2 Sample size, 2 Outcome (30 synthetic pairs).
  - Evaluation plan: Direct LLM vs Retrieval + NLI vs CiteGuard.
  - Metrics: Accuracy, Precision, Recall, Macro-F1, Recall@K.
- **Slide 10:** Layered architecture (Presentation / Processing / Scientific data sources / Verification engine / Explainability & report).
- **Slide 11:** Streamlit UI mockup (illustrative values — CiteGuard's real UI displays only actual computed values).

### Methodology Alignment & Hardware Adaptation Note

The PPT mentions **Sentence Transformers + FAISS** and **NLI**. On the user's 4 GB RAM / Python 3.15 Windows laptop, installing PyTorch/Transformers/FAISS is impractical as a mandatory dependency. Therefore:
- Default retrieval backend: pure-Python **BM25 + TF-IDF cosine hybrid** (`backend="bm25_tfidf"`), with optional pluggable `sentence_transformers` + `faiss` hook when available.
- Default NLI backend: **transparent deterministic lexical NLI heuristic** (`backend="lexical_heuristic_nli"`) combined with structured scientific attribute alignment and optional LLM contextual judge via the free-tier `ProviderManager`. An optional HuggingFace Transformers NLI adapter is provided behind `CITEGUARD_NLI_ENABLED=1` and never claimed to be active when disabled.
- Both adaptations are explicitly documented in `METHODOLOGY.md`, `LIMITATIONS.md`, and UI status captions.

---

## 6. Two Independent AI Switching Systems

1. **System 1 — In-Application AI Inference Switching (`modules/llm_provider/`):**
   Automatically rotates across *explicitly configured free-tier* inference providers (OpenRouter free models, Groq free tier, Google AI Studio free tier, generic OpenAI-compatible free endpoint) when rate-limited (HTTP 429), quota-exhausted, or temporarily unavailable (HTTP 5xx/timeout/connection). Never silently uses paid models; pauses safely and preserves checkpoints if all free providers are exhausted.

2. **System 2 — Development AI Coding-Agent Handoff (Markdown Docs):**
   Not code inside CiteGuard. Continuous handoff workflow via `PROJECT_AUDIT.md`, `IMPLEMENTATION_PLAN.md`, `PROJECT_PROGRESS.md`, `ARCHITECTURE.md`, `METHODOLOGY.md`, `EVALUATION.md`, and `LIMITATIONS.md` so any coding agent (Antigravity, Gemini CLI, Codex, Copilot, etc.) can inspect the single shared `CiteGuard_Main` folder, verify progress against source code, run tests, and resume from the exact next task.
