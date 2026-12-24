# CiteGuard

CiteGuard is an academic research project for studying scientific citation
support. **Stage 2** implements local manuscript PDF processing, bibliography
extraction, in-text citation extraction, and citation-to-reference mapping.
**Stage 3A** optionally adds LLM-based claim identification and atomic claim
decomposition. Citation-bearing sentences are still candidates only and are
not judged for factual support.

## Stage 2 status

Implemented:

- Single-PDF upload with validation and local, collision-safe storage.
- PyMuPDF page text, text blocks, coordinates, metadata, paragraphs, and
  traceable sentence extraction.
- Conservative, layout-aware segmentation of publication metadata from
  manuscript content, with uncertain blocks retained for review.
- Reference-section separation and conservative entry metadata extraction.
- Rule-based numbered and author-year citation detection and mapping.
- JSON output under `data/processed/` and an interactive Streamlit results view.

Not implemented: final claim classification, external evidence retrieval,
NLI/evidence verification, mismatch detection, or final verification reports.
These belong to later stages.

## Project structure

```text
CiteGuard/
├── app.py
├── config/
├── modules/
│   ├── pdf_processing/
│   │   ├── pipeline.py
│   │   ├── processor.py
│   │   └── storage.py
│   ├── citation_extraction/
│   │   └── extractor.py
│   ├── claim_identification/     # planned
│   ├── claim_decomposition/      # planned
│   ├── evidence_retrieval/       # planned
│   ├── evidence_verification/    # planned
│   ├── mismatch_detection/       # planned
│   └── report_generation/        # planned
├── data/
│   ├── uploads/
│   └── processed/
├── tests/
└── utils/
```

### Stage 2 modules

- `modules/pdf_processing/processor.py`: validates PDF extension, signature,
  encryption, and integrity; extracts document metadata, raw page text, ordered
  text blocks and coordinates, cleaned page text, and paragraphs.
- `modules/pdf_processing/pipeline.py`: assembles extraction, bibliography,
  sentence, and citation results into the versioned JSON data structure.
- `modules/pdf_processing/storage.py`: saves validated source PDFs and JSON
  results under unique safe local filenames without overwriting existing files.
- `modules/citation_extraction/extractor.py`: separates bibliography entries,
  extracts conservative metadata, splits body text into sentences, detects
  citations, and maps citation IDs to bibliography entries.
- `app.py`: accepts one manuscript and displays actual extraction results,
  summary metrics, warnings, and the downloadable JSON.

## Structured JSON schema

Each result has `schema_version` (`1.2`) and these top-level sections:

- `document`: original filename, byte size, page count, PDF metadata, and the
  local stored filename/path.
- `pages`: physical one-based PDF page number, original extracted text,
  cleaned text, dimensions, and text blocks with original/cleaned text,
  coordinates, typography cues, segment category, and repeated-header/footer
  flags. The page-level text retains publisher metadata for traceability.
- `segments`: block-level, page-traceable segments classified as
  `scientific_content`, `uncertain`, publication metadata categories, or
  `bibliography`.
- `publication_metadata`: confidently excluded publisher content with its
  category, original text, PDF page, coordinates, and classification reason.
- `uncertain_segments`: metadata-like content that is not confidently
  classified; it remains in `paragraphs` and citation detection for review.
- `paragraphs`: manuscript paragraphs only, each with a stable paragraph ID,
  original and cleaned text, physical page, block ID, coordinates, and segment
  category. Publication metadata and bibliography content are excluded.
- `sentences`: manuscript sentences with stable IDs, page and paragraph
  traceability, coordinates, segment category, and a candidate-citation-bearing
  flag. Publication metadata is not sent to citation detection.
- `citation_bearing_sentences`: candidate sentences and their citation IDs.
- `citations`: each marker, associated sentence and context, physical page,
  citation format, expected and mapped reference IDs, mapping status, and a
  reason when the mapping is incomplete or ambiguous.
- `false_positive_citations`: high-confidence year expressions classified as
  dataset, benchmark, challenge, or performance labels rather than citations,
  kept separate from unresolved citation candidates.
- `references`: reference ID, original text, authors/year/title/DOI when
  extractable, source page range/pages, and `segment_category: bibliography`.
  Missing metadata is JSON `null`.
- `citation_to_reference_mappings` and `unresolved_citations`; ambiguous
  candidates remain visible for manual review.
- `warnings`: scanned/no-text pages, absent bibliography, ambiguous mappings,
  and other processing notes.
- Optional `claim_processing`: Stage 3A sentence identification, atomic claims,
  claim type, preserved original citation markers/reference IDs, and warnings.

Version 1.2 is additive: it adds `segments`, `publication_metadata`, and
`uncertain_segments`, and adds segment categories to existing page blocks,
paragraphs, sentences, citations, and references. Classification reasons are
available on segment, block, paragraph, and metadata records. Existing citation
and reference fields remain available. Original page text is unchanged;
normalized page text still includes visible publisher metadata, while citation
detection runs only on manuscript paragraphs.

The classifier uses explicit publisher labels, adjacent same-column blocks,
coordinates, font size/weight cues, page context, and section headings. It
recognizes recommended citations, copyright/licensing, affiliations,
correspondence, publication dates, editors/reviewers, journal details,
acknowledgements, funding, conflict-of-interest, ethics/approval,
informed-consent, and data-availability declarations. It does not classify an
entire first page or column as metadata.

## Supported citations

- Numbered square brackets: `[1]`, `[1, 2]`, `[1–4]`, including ASCII hyphen
  ranges such as `[1-4]`.
- Numbered parentheses: `(1)`, `(1, 2)`, `(1–4)`, when the matching numbered
  bibliography entries exist and nearby context does not resemble a figure,
  table, equation, section, year, or mathematical expression.
- Author-year citations such as `(Smith et al., 2022)`, narrative citations,
  and organizational authors when author and year can be matched to an
  extracted reference.

Numbered ranges are expanded to individual IDs while the original marker is
preserved. Missing or partial numeric mappings remain unresolved. Unmatched
name-year forms use bibliography matches, citation-style consistency, and
sentence context; uncertain forms remain ambiguous, while high-confidence
dataset/benchmark/year labels are recorded separately rather than mapped.

## Windows setup and commands

Run commands from the project root (the folder containing `app.py`). Use the
existing project environment; do not create another environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Run the unit tests and integration tests against the three development PDFs:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

To process one of the sample manuscripts manually, start the app, upload
`data/uploads/paper 1.pdf`, `paper 2.pdf`, or `paper 3.pdf`, and click
**Process Manuscript**. Review the page text, citation-bearing sentences,
references, mapping statuses, and warnings in the five result tabs. Excluded
publication metadata appears separately in Processing Warnings; the existing
citation mapping and false-positive diagnostics are unchanged. Download the
JSON and confirm a uniquely named result also appears in `data/processed/`. The
original sample PDFs are not changed.

## Stage 3A recommended LLM setup

Stage 3A is opt-in. Stage 2 remains fully local and does not call any model.
The recommended initial setup is a JSON-capable OpenAI model such as
`gpt-4o-mini`, configured in a local `.env` file:

```dotenv
CITEGUARD_LLM_PROVIDER=openai
CITEGUARD_LLM_MODEL=gpt-4o-mini
CITEGUARD_LLM_API_KEY=replace-with-your-key
CITEGUARD_LLM_BATCH_SIZE=10
CITEGUARD_LLM_TIMEOUT_SECONDS=60
```

For a compatible hosted or local OpenAI-style endpoint:

```dotenv
CITEGUARD_LLM_PROVIDER=openai-compatible
CITEGUARD_LLM_MODEL=your-compatible-model-name
CITEGUARD_LLM_API_KEY=your-key-if-required
CITEGUARD_LLM_BASE_URL=https://provider.example/v1
```

Keep the API key in `.env`, not in source control. `OPENAI_API_KEY` is also
accepted as a fallback. Set `CITEGUARD_LLM_PROVIDER=none` to explicitly disable
external calls. Real provider use may incur cost and must be enabled from the
app's **Stage 3A LLM setup** expander after you understand the provider's pricing
and data policies.

The project can be configured for GroqCloud free-tier access with:

```dotenv
CITEGUARD_LLM_PROVIDER=openai-compatible
CITEGUARD_LLM_MODEL=openai/gpt-oss-20b
CITEGUARD_LLM_API_KEY=your-groq-api-key
CITEGUARD_LLM_BASE_URL=https://api.groq.com/openai/v1
CITEGUARD_LLM_BATCH_SIZE=5
CITEGUARD_LLM_TIMEOUT_SECONDS=120
```

When enabled, the app sends only the Stage 2 sentence text and IDs to the
configured provider, in configurable batches. It validates JSON shape and
preserves citation metadata locally. If the key or provider is unavailable,
the app records a processing warning and does not generate fabricated claims.

Groq uses the official `groq` Python SDK because the original `urllib`
chat-completions request could encounter provider/network security responses.
The SDK normalizes `https://api.groq.com/openai/v1` to the SDK base
`https://api.groq.com`, since the SDK adds `/openai/v1/chat/completions`
itself. HTTP 403 responses are not retried.

Stage 3A successful identification and decomposition batches are checkpointed
under `data/checkpoints/`. Checkpoints are keyed by PDF content hash, provider,
model, base URL, batch size, and pilot mode. Use the Streamlit
**View previous or resumable results** section to load an existing JSON result,
or re-upload the matching PDF and enable **Resume incomplete checkpoint** to
continue without repeating successful batches.

## Dependencies and privacy

- Streamlit provides the interface.
- PyMuPDF extracts text, page metadata, and block coordinates.
- pytest runs the automated test suite.
- python-dotenv loads local project settings.
- Stage 3A uses the standard-library HTTP client for an OpenAI-compatible
  chat-completions API by default. Groq requests use the official `groq` SDK,
  which provides standard API authentication and bounded SDK retries.

Uploaded PDFs and generated JSON stay in the local `data/` folders. No external
scholarly APIs, OCR, API keys, or AI models are used in Stage 2. Local upload
and output directories are ignored by Git.

## Known limitations

- Scanned/image-only pages do not yield text; the app warns and does not run OCR.
- PDF reading order is heuristic for two-column layouts; complex layouts,
  tables, equations, footnotes, ligatures, and publisher-specific encodings can
  still produce imperfect text.
- Repeated header/footer removal is a normalized-text and page-margin
  heuristic; original extracted page text remains available for checking.
- Publication metadata segmentation is conservative and rule based. Unusual
  publisher layouts, scanned pages, merged text blocks, or metadata without
  recognizable labels may remain in scientific text or be flagged as uncertain;
  review the original page text and coordinates.
- Bibliography headings and entries use common heading and numbering/author-year
  patterns. Unusual ordering, unnumbered formats, references embedded in a
  single unstructured block, or malformed references may not split cleanly.
- Authors, titles, and DOI values are extracted conservatively and may be
  `null`; citation matching is rule based and can leave valid citations
  unresolved or name-year expressions ambiguous. Context heuristics can still
  confuse an uncited organization with a dataset or benchmark label.
- Sentence boundaries and citation styles outside those listed above may be
  imperfect or unsupported.
- Citation-bearing sentences are not yet claims, and a successful mapping does
  not establish that the cited work supports the sentence.
- Stage 3A claim identification and decomposition depend on an external model
  when enabled; provider/model quality, cost, availability, and privacy policies
  vary. Without a configured key, no claims are fabricated and a warning is
  returned.
- Stage 3A does not classify atomic claims as supported or unsupported, retrieve
  evidence, or detect mismatches.
