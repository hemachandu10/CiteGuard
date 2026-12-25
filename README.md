# CiteGuard

**An Evidence-Aware Framework for Fine-Grained Scientific Claim Verification and Citation Misrepresentation Detection**

CiteGuard is an evidence-auditing framework for research manuscripts. It extracts traceable text and citations from uploaded PDFs, decomposes and classifies atomic factual claims, attributes each claim to its intended citation marker, retrieves evidence from exact cited papers or five free scholarly APIs, aligns 11 scientific attributes to detect fine-grained mismatches, selectively runs dual verification for disputed cited claims, aggregates citation-level verdicts, and exports downloadable reports (JSON, Markdown, HTML, PDF).

> **Academic Disclosure:** CiteGuard evaluates alignment between claims and retrieved/cited evidence. It does **not** establish absolute scientific truth.

## Four Research Contributions

1. **Scientific Attribute Alignment (`modules/mismatch_detection/`):** Extracts and compares 11 scientific attributes (numerical values/percentages, sample size, population, intervention, outcomes, direction, causal strength, temporal scope, experimental conditions, scope/generalization, missing context/qualifiers) rather than relying only on semantic similarity.
2. **Atomic Claim–Citation Attribution (`modules/claim_decomposition/`):** Decomposes compound sentences into atomic claims and scopes each claim to its intended citation marker(s), preserving full traceability (`sentence → paragraph → page → marker → reference → atomic claim`).
3. **Selective Dual Verification (`modules/evidence_verification/dual_verification.py`):** Runs a second verification pass only for disputed/uncertain cited claims, retaining both passes, reporting agreement/disagreement transparently, and honestly labeling model/evidence independence.
4. **Fine-Grained Mismatch Benchmark (`data/benchmarks/`, `modules/evaluation/`):** Reproducible synthetic pilot benchmarks (30 classification statements + 36 controlled mismatch pairs covering all 11 categories) paired with real-dataset SciFact evaluation.

## Technologies & Architecture

- **Core:** Python (`3.15.3` in existing `.venv`), Streamlit (`1.69.0`), PyMuPDF (`1.28.2`), `pytest`, `python-dotenv`, `requests`, `groq`.
- **Hardware-friendly defaults (4 GB RAM, ₹0 budget):** Pure-Python **BM25+TF-IDF** retrieval (`bm25_tfidf`) and transparent lexical heuristic NLI (`lexical_heuristic_nli`). Optional neural NLI (`CITEGUARD_NLI_ENABLED=1`) and dense Sentence-Transformers/FAISS (`CITEGUARD_DENSE_RETRIEVAL=1`) are modular hooks disabled by default.
- **Scholarly sources:** Official-API adapters for **arXiv, OpenAlex, Semantic Scholar, PubMed, and Europe PMC** with title-overlap relevance guards and failure-free caching.
- **Schema versions (additive):** Stage 2 `1.2` → Stage 3A `3A.1` → Verification `2.0`.
- See [ARCHITECTURE.md](ARCHITECTURE.md) and [METHODOLOGY.md](METHODOLOGY.md) for diagrams and details.

## Feature Status Summary

| Component | Status | Notes |
|---|---|---|
| Stage 2 PDF & citation mapping (`1.2`) | **Implemented & tested** | Fixed DOI continuation bleed & Appendix boundary (`10/30 → 31/31` mapped on arXiv PDF) |
| Stage 3A LLM claim ID & decomposition (`3A.1`) | **Implemented & tested** | Opt-in, checkpointed, resumable |
| Free-tier multi-provider LLM fallback (`modules/llm_provider/`) | **Implemented (unit-tested w/ mocks)** | OpenRouter (`:free` enforced), Groq, Google AI Studio, OpenAI-compat; **no paid fallback** |
| Stage 3B decomposer, attribution & classifier | **Implemented & tested** | `CITED_FACTUAL`, `UNCITED_FACTUAL`, `NON_FACTUAL` excluded, `CLASSIFICATION_UNCERTAIN` preserved |
| Retrieval & 5 scholarly API adapters | **Implemented (unit-tested w/ mocks)** | Live APIs require internet & respect rate limits |
| Attribute alignment & 11-category mismatch taxonomy | **Implemented & tested** | Positive + negative tests for all 11 Slide 6 categories + `OTHER` |
| Dual verification & citation-level aggregation | **Implemented & tested** | Retains both passes; separates `SOURCE_UNAVAILABLE` from `CONTRADICTED` |
| Downloadable reports (JSON, Markdown, HTML, PDF) | **Implemented & tested** | Full traceability preserved |
| Synthetic pilot benchmarks (30 + 36 items) | **Evaluated** | Sanity check only — see [EVALUATION.md](EVALUATION.md) |
| SciFact dev evaluation (300 claims, 5,183 abstracts) | **Evaluated (offline)** | Recall@10 `0.9253`; end-to-end Macro-F1 `0.4692` (no LLM/neural NLI) |
| Live API integration checks | **Opt-in tests added** | Disabled by default (`CITEGUARD_LIVE_SCHOLARLY_TEST=1`, `CITEGUARD_LIVE_LLM_TEST=1`) |

## Installation & Setup (Windows PowerShell)

```powershell
cd c:\Users\Dell\CiteGuard_Workspace\CiteGuard_Main

# Reuse the existing virtual environment
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Copy environment template (optional; CiteGuard runs offline without keys)
Copy-Item .env.example .env
```

## Configuring Optional Free-Tier AI Providers

Edit `.env` (never commit `.env` or real API keys):

```dotenv
CITEGUARD_LLM_PROVIDER=none          # openrouter | groq | google | openai-compatible | none
CITEGUARD_LLM_MODEL=openai/gpt-oss-20b
CITEGUARD_FALLBACK_PROVIDERS=openrouter,google
GROQ_API_KEY=
OPENROUTER_API_KEY=
OPENROUTER_MODEL=meta-llama/llama-3.3-70b-instruct:free
GOOGLE_API_KEY=
```

OpenRouter fallback models must end with `:free`. Paid OpenAI models are **never** used as an automatic fallback. Click **Check configured providers** inside the Streamlit app to verify connectivity safely without exposing credentials.

## Running CiteGuard, Tests & Demonstrations

```powershell
# Launch the Streamlit web interface
.\.venv\Scripts\python.exe -m streamlit run app.py

# Run the complete offline pytest suite (167 passed, 0 failed, 13 skipped)
.\.venv\Scripts\python.exe -m pytest -q

# Run reproducible end-to-end demo (writes JSON/MD/HTML/PDF to data/evaluation/demo_output/)
.\.venv\Scripts\python.exe scripts/run_demo.py

# Run synthetic pilot benchmarks
.\.venv\Scripts\python.exe modules/evaluation/run_evaluation.py

# Run official SciFact dev evaluation (requires extracted data under data/benchmarks/scifact/)
.\.venv\Scripts\python.exe modules/evaluation/run_scifact.py

# Optional live free-tier checks (requires .env keys)
# $env:CITEGUARD_LIVE_SCHOLARLY_TEST="1"; .\.venv\Scripts\python.exe -m pytest tests/test_live_integrations.py
# $env:CITEGUARD_LIVE_LLM_TEST="1";       .\.venv\Scripts\python.exe -m pytest tests/test_live_integrations.py
```

## Free Deployment (Streamlit Community Cloud)

1. Push the repository (without `.env` or local `data/` contents) to GitHub.
2. In Streamlit Community Cloud, create a new app pointing to `app.py` on your chosen branch.
3. Under **Advanced settings**, choose Python `3.11` or `3.12` (recommended for prebuilt wheels; local dev used `3.15.3`).
4. Add secrets under **App settings → Secrets** (never commit secrets to Git):
   ```toml
   CITEGUARD_LLM_PROVIDER = "none"   # or "groq" / "google" / "openrouter"
   CITEGUARD_MULTI_USER = "1"        # isolates storage per browser session
   # GROQ_API_KEY = "..."
   # GOOGLE_API_KEY = "..."
   # OPENROUTER_API_KEY = "..."
   # OPENROUTER_MODEL = "meta-llama/llama-3.3-70b-instruct:free"
   ```
5. **Storage & Retention Notice:**
   - CiteGuard enforces a **Single Current Research Paper Retention Policy** (maximum `1` paper per namespace) and bounded TTL/size scholarly caching (`CITEGUARD_SCHOLARLY_CACHE_TTL_DAYS=7`, `CITEGUARD_SCHOLARLY_CACHE_MAX_ENTRIES=100`, `CITEGUARD_SCHOLARLY_CACHE_MAX_MB=10`).
   - Free cloud filesystems are **ephemeral**: uploaded papers and manifests may be removed after app restarts or redeployments.
   - Without authentication/login, `CITEGUARD_MULTI_USER=1` isolates browser sessions via `st.session_state`, which does **not** provide durable cross-restart user identity.

## Key Known Limitations

- CiteGuard is an **evidence-auditing framework**, not an absolute scientific truth engine.
- Offline default mode uses `bm25_tfidf` and `lexical_heuristic_nli` (4 GB RAM friendly); without neural NLI or an LLM judge, accuracy plateaus around **48.3%** on real biomedical SciFact dev claims despite **92.5% Recall@10** retrieval.
- Synthetic pilot scores (`1.000` on 36 controlled pairs) must **not** be reported as real-world accuracy.
- Live LLM and scholarly API calls are verified via mocked tests and opt-in checks (no `.env` keys configured locally).
- Paywalled or unreachable referenced papers report `SOURCE_UNAVAILABLE` (never `CONTRADICTED`). Place local reference PDFs in `data/reference_pdfs/` (e.g., `ref_12.pdf`) when available.
- Scanned image-only PDFs are warned about without OCR.
- `HallucinationNerd_Reference` has no `LICENSE` file; no code was copied from it.

## Documentation & Handoff

- [PROJECT_AUDIT.md](PROJECT_AUDIT.md) · [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) · [PROJECT_PROGRESS.md](PROJECT_PROGRESS.md)
- [ARCHITECTURE.md](ARCHITECTURE.md) · [METHODOLOGY.md](METHODOLOGY.md) · [EVALUATION.md](EVALUATION.md) · [LIMITATIONS.md](LIMITATIONS.md)
