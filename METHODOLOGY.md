# CiteGuard — Implemented Research Methodology

CiteGuard is an **evidence-auditing framework** for research manuscripts. It evaluates whether cited or independently retrieved scientific evidence aligns with factual claims; it does not establish absolute scientific truth.

## 1. End-to-End Pipeline

1. **Manuscript PDF Extraction & Citation Mapping (Stage 2):** PyMuPDF extracts page text, layout blocks, coordinates, publication metadata, bibliography entries, and numbered/author-year in-text citations mapped to references.
2. **Candidate Claim Identification & Atomic Decomposition (Stage 3A / Offline Fallback):** Uses opt-in LLM batch processing with checkpointing (`modules/claim_identification/`), or deterministic clause splitting (`modules/claim_decomposition/decomposer.py`) when offline.
3. **Atomic Claim–Citation Attribution (Contribution 2):** Binds each atomic claim to only the citation marker(s) belonging to its clause using explicit marker presence, single-citation inference, or marker-span overlap scoring (`EXPLICIT`, `INFERRED_SINGLE`, `INFERRED_SCOPED`, `AMBIGUOUS`, `UNCITED`). Preserves `sentence_id → paragraph_id → page_number → citation_marker → reference_id → atomic_claim_id`.
4. **Post-Decomposition Individual Claim Classification:** Classifies *each atomic claim* into:
   - `CITED_FACTUAL` → routed to exact cited paper(s).
   - `UNCITED_FACTUAL` → routed to multi-source scholarly search.
   - `NON_FACTUAL` → excluded from retrieval and LLM verification.
   - `CLASSIFICATION_UNCERTAIN` → retained for human review (not silently dropped).
5. **Evidence Acquisition:**
   - **Cited factual claims:** Local PDF store → arXiv PDF → Unpaywall OA PDF → title-guarded OpenAlex / arXiv / Semantic Scholar / PubMed / Europe PMC lookup. Unreachable references receive `SOURCE_UNAVAILABLE` (never `CONTRADICTED`).
   - **Uncited factual claims:** Multi-source search across OpenAlex, arXiv, Semantic Scholar, PubMed, and Europe PMC with deduplication, failure-free caching, and transparent conflict detection.
   - Availability levels tracked explicitly: `FULL_TEXT`, `ABSTRACT_ONLY`, `METADATA_ONLY`, `UNAVAILABLE`.
6. **Evidence Retrieval:** Page-aware overlapping chunking ranked per atomic claim via pure-Python **BM25 + TF-IDF cosine hybrid** (`bm25_tfidf`). Optional dense `sentence_transformers` + `faiss` hook is disabled by default for 4 GB RAM compatibility.
7. **Verification Engine & Scientific Attribute Alignment (Contribution 1):**
   - Modular NLI adapter: transparent `lexical_heuristic_nli` default; optional neural NLI (`CITEGUARD_NLI_ENABLED=1`).
   - Structured comparison across 11 scientific attributes: numerical values/percentages, sample size, population/demographics, intervention/treatment/model, outcomes/metrics, result direction, causal strength, temporal scope, experimental conditions, scope/generalization, and missing qualifications/context.
   - Verifies quoted evidence substrings against source text.
   - Generates grounded correction suggestions when concrete evidence values exist.
8. **Fine-Grained Mismatch Taxonomy (Slide 6 + OTHER):** `NUMERICAL_MISMATCH`, `POPULATION_MISMATCH`, `SAMPLE_SIZE_MISMATCH`, `INTERVENTION_MISMATCH`, `OUTCOME_MISMATCH`, `CAUSAL_OVERSTATEMENT`, `SCOPE_MISMATCH`, `TEMPORAL_MISMATCH`, `EXPERIMENTAL_CONDITION_MISMATCH`, `DIRECTIONAL_MISMATCH`, `MISSING_CONTEXT`, `OTHER`.
9. **Selective Dual Verification (Contribution 3):** Triggered only for disputed/uncertain cited claims (`CONTRADICTED`, `INSUFFICIENT_EVIDENCE`, mismatch present, or confidence < 0.7). Retrieves alternate/independent evidence and prefers a secondary configured provider/model when available. Preserves BOTH passes, honestly labels `model_independence` (`independent_model`, `separate_pass_same_model`, or `deterministic_local_pass`), and flags conflicts as `CONFLICTING_VERIFICATION`.
10. **Citation-Level Aggregation:** Aggregates atomic verdicts per citation marker (`SUPPORTED`, `PARTIALLY_SUPPORTED`, `CONTRADICTED`, `INSUFFICIENT_EVIDENCE`, `CONFLICTING_VERIFICATION`) while keeping `SOURCE_UNAVAILABLE` and processing failures separate.
11. **Report Generation:** Exports traceable JSON, Markdown, self-contained HTML, and PyMuPDF PDF reports.

## 2. Two Independent AI Switching Mechanisms

1. **In-Application Inference Fallback (`modules/llm_provider/`):** Automatic rotation across explicitly configured *free-tier* providers (`openrouter` `:free` models, `groq`, `google`, `openai-compatible`) on rate limits, daily quota exhaustion, or temporary unavailability. Never silently falls back to paid APIs.
2. **Coding-Agent Handoff Workflow:** Maintained through `PROJECT_AUDIT.md`, `IMPLEMENTATION_PLAN.md`, `PROJECT_PROGRESS.md`, and this document so another coding agent can safely continue work in `CiteGuard_Main`.
