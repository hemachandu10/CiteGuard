# CiteGuard Project Status

## Purpose

CiteGuard is an ongoing final-year research project for scientific claim
verification and citation misrepresentation detection in research manuscripts.
The implemented pipeline currently supports local PDF processing and optional
LLM-assisted factual claim identification and atomic claim decomposition.
It does not yet verify claims against external scholarly evidence.

## Current completion status

### Stage 1: Project initialization - Completed

- Streamlit application shell and processing workflow.
- Modular source layout for PDF processing, citation extraction, claim
  identification, and planned later stages.
- Local configuration through `.env` and environment variables.
- Unit and Streamlit application tests.
- Local upload, processed-output, and Stage 3A checkpoint storage.

### Stage 2: PDF processing and citation mapping - Completed

- PDF upload and validation, including extension, signature, encryption, and
  basic integrity checks.
- PyMuPDF extraction of document metadata, page text, text blocks,
  coordinates, cleaned text, and paragraphs.
- Conservative section-aware manuscript, publication-metadata, uncertain
  segment, and bibliography classification.
- Traceable sentence extraction with stable IDs and page/paragraph references.
- Bibliography heading detection and reference entry parsing.
- Conservative extraction of reference authors, years, titles, and DOI values.
- Rule-based numbered and author-year in-text citation detection.
- Citation-to-reference mapping, unresolved/ambiguous diagnostics, and
  separate false-positive citation expressions.
- Collision-safe PDF and JSON storage under `data/uploads/` and
  `data/processed/`.
- Downloadable structured Stage 2 JSON results and a Streamlit results interface.

The Stage 2 structured JSON uses `schema_version: "1.2"` and preserves original
page text, normalized text, block coordinates, paragraph and sentence
traceability, publication-metadata segments, references, and citation mappings.

### Stage 3A: Factual claim identification and atomic decomposition - Completed

- Opt-in LLM claim processing integrated with the existing Streamlit workflow.
- Conservative local metadata filtering before an LLM call.
- Factual sentence identification using an external JSON-capable model.
- Claim type classification between `externally_verifiable` and
  `study_specific`.
- Atomic claim decomposition for factual candidate sentences.
- Preservation of the original sentence, page, paragraph, citation markers,
  and mapped candidate reference IDs on each atomic claim.
- JSON response shape validation and partial-processing diagnostics.
- In-process LLM batch caching, bounded retries for temporary Groq HTTP 429
  responses, and HTTP 403 handling without retries.
- Persistent Stage 3A checkpoints keyed by source PDF hash, provider, model,
  base URL, batch size, pilot mode, and metadata-filter version.
- Resume support for incomplete checkpoints and reuse of successful batches.
- Configurable pilot mode for processing only the first 20 Stage 2 sentences.
- Groq integration using the official `groq` SDK with
  `openai/gpt-oss-20b` as the intended Groq model.
- OpenAI-compatible HTTP support as an alternative hosted endpoint.
- Stage 3A structured data uses `schema_version: "3A.1"` under
  `result.claim_processing`.

## Existing major modules

- `modules/pdf_processing/processor.py`: PDF validation and text/page/block
  extraction.
- `modules/pdf_processing/pipeline.py`: Stage 2 result assembly.
- `modules/pdf_processing/storage.py`: collision-safe local file storage.
- `modules/citation_extraction/extractor.py`: bibliography, sentence, citation,
  reference, and mapping extraction.
- `modules/claim_identification/claim_processor.py`: metadata filtering,
  claim identification, atomic decomposition, checkpointing, and result
  accounting.
- `modules/claim_identification/llm_service.py`: Groq SDK and OpenAI-compatible
  LLM adapters.
- `modules/claim_identification/checkpoint.py`: persistent checkpoint and
  configuration-key helpers.
- `app.py`: upload, processing controls, saved-result loading, and results UI.
- `config/settings.py`: project, data, and environment configuration.
- `tests/`: unit tests and Streamlit integration tests covering PDF processing,
  citation mapping, metadata filtering, claim decomposition, and UI behavior.

## Existing functionality

1. Validate and save an uploaded PDF.
2. Extract page text and block-level layout data with PyMuPDF.
3. Separate publication metadata, uncertain segments, manuscript paragraphs,
   and bibliography entries.
4. Extract and map numbered and author-year citation markers to references.
5. Record unresolved or ambiguous citations and likely false positives.
6. Save a traceable structured JSON result.
7. Optionally send Stage 2 sentences to a configured external LLM in batches.
8. Filter obvious metadata locally before sending sentences to the LLM.
9. Identify factual candidates and classify them as externally verifiable or
   study-specific.
10. Decompose factual candidates into atomic claims.
11. Preserve citation and reference candidates for subsequent stages.
12. Persist and resume successful Stage 3A batches.

No live provider call or API-key lookup is required to read this project status
or to run the Stage 2 and existing test workflows.

## Known limitations

- Scanned or image-only PDF pages require OCR, which is not implemented.
- Layout reading order is heuristic and may be imperfect for complex columns,
  tables, equations, footnotes, ligatures, and uncommon publisher encodings.
- Header/footer, publication-metadata, bibliography, and section segmentation
  use conservative rules and can miss unusual layouts or mixed content.
- Reference metadata extraction is not authoritative; authors, titles, and DOI
  values may remain missing or incomplete.
- Citation matching is rule based and can leave valid citations unresolved or
  ambiguous.
- Sentence boundaries and citation styles outside the supported patterns may
  be inaccurate.
- Stage 3A depends on an external model and requires explicit opt-in.
- Provider availability, response quality, privacy terms, quotas, and costs can
  affect Stage 3A results.
- Stage 3A is not a fact-verification verdict. It does not prove whether an
  atomic claim is true or whether its cited source supports it.
- Atomic claim classification is based on model output and metadata heuristics,
  not independent evidence.
- The Groq free-tier path can encounter quota or network restrictions, and
  partial results are therefore possible.
- Duplicate and checkpoint reuse depends on reliable source hashes and matching
  provider/model/configuration values.
- The `claim_decomposition` package is a placeholder; current decomposition
  implementation is in `claim_processor.py`.
- Stage 3A package placeholders should not be interpreted as completed later
  pipeline stages.

## Remaining stages

### Stage 3B: Claim classification and atomic claim-citation attribution

- Refine final claim classes.
- Associate each atomic claim with the most relevant citation markers and
  candidate references.
- Represent unsupported or unlinked claims explicitly.

### Stage 4: Cited document acquisition and independent scholarly retrieval

- Resolve bibliographic records and obtain cited documents from available
  legitimate, free, or locally indexed sources.
- Support independent scholarly searches across disciplines.
- Record retrieval failures and source provenance.

### Stage 5: Evidence retrieval

- Segment retrieved documents and index evidence passages.
- Use Sentence Transformers embeddings and FAISS for focused retrieval.
- Preserve source, page or section, and passage provenance.

### Stage 6: Evidence-based verification using NLI

- Compare atomic claims with retrieved passages.
- Produce evidence-grounded entailment, contradiction, or neutral judgments.
- Avoid treating NLI results as evidence of truth without sufficient context.

### Stage 7: Scientific attribute mismatch detection

- Compare scientific attributes such as population, intervention, comparison,
  outcome, magnitude, direction, timeframe, and context.
- Produce claim verdict and citation-support verdict separately.
- Report mismatch and uncertainty reasons.

### Stage 8: Evidence-grounded explanations and manuscript report

- Explain final verdicts using relevant evidence excerpts and source metadata.
- Generate manuscript-level analysis, per-claim summaries, and citation
  misrepresentation diagnostics.
- Keep uncertain and unverified claims distinct from disproved claims.

### Stage 9: Dataset-based evaluation and baseline comparison

- Add reproducible labeled datasets or benchmarks.
- Measure claim identification, decomposition, citation attribution,
  retrieval, verification, and mismatch-detection performance.
- Compare against appropriate baselines and report limitations.

## Implementation constraints

- Preserve the existing Groq integration and working Stage 2/3A functionality.
- Do not require paid APIs, Ollama, local GPU usage, or unrelated heavy services.
- Keep implementations simple and modular.
- Minimize API calls and avoid repeated work through local caching/checkpoints.
- Maintain support for research manuscripts across multiple disciplines.
- Keep uploads and generated outputs in local project data directories.
- Do not add downstream verification behavior until the corresponding stage is
  explicitly implemented.
