# CiteGuard — Evaluation Report

> **IMPORTANT SCIENTIFIC DISCLAIMER:**
> All quantitative numbers below were produced locally by `modules/evaluation/run_evaluation.py` on **SYNTHETIC pilot datasets** (`data/benchmarks/claim_classification_pilot.json` and `data/benchmarks/mismatch_benchmark_pilot.json`). They verify engineering correctness on controlled test cases and **must NOT be reported as real-world scientific manuscript accuracy or SciFact performance**.

## 1. Datasets

| Dataset | Location | Size | Status |
|---|---|---|---|
| Claim classification pilot | `data/benchmarks/claim_classification_pilot.json` | 30 statements (10 cited factual, 10 uncited factual, 10 non-factual) | **SYNTHETIC — Evaluated** |
| Fine-grained mismatch pilot | `data/benchmarks/mismatch_benchmark_pilot.json` | 36 pairs (10 supported paraphrases + 26 controlled mismatches covering all 11 Slide 6 categories) | **SYNTHETIC — Evaluated** |
| SciFact (1,409 claims) | Not bundled in repo | 1,409 claims | Not yet run locally |
| Development PDFs (`paper 1-3.pdf`) | Referenced in Stage 2 tests | 3 manuscripts | Absent from clone (gitignored); `2612.14537v1_d2e89868.pdf` present |

## 2. Claim Classification Pilot Results (30 SYNTHETIC Statements)

Command: `.\.venv\Scripts\python.exe modules/evaluation/run_evaluation.py`

| Metric | Value |
|---|---|
| Accuracy | **0.9333** (28 / 30) |
| Macro Precision | 0.7500 (4-label set including `CLASSIFICATION_UNCERTAIN`) |
| Macro Recall | 0.7000 |
| Macro F1 | 0.7222 |
| `CITED_FACTUAL` (P / R / F1) | 1.000 / 1.000 / **1.000** (10/10) |
| `UNCITED_FACTUAL` (P / R / F1) | 1.000 / 0.800 / **0.889** (8/10; 2 flagged `CLASSIFICATION_UNCERTAIN` for review) |
| `NON_FACTUAL` (P / R / F1) | 1.000 / 1.000 / **1.000** (10/10) |

The 2 misses (`CC15`, `CC18`) were intentionally routed to `CLASSIFICATION_UNCERTAIN` rather than falsely dropped as `NON_FACTUAL`.

## 3. Fine-Grained Mismatch Pilot & Ablations (36 SYNTHETIC Pairs)

All systems were evaluated on the exact same 36 controlled pairs using `nli_backend="lexical_heuristic_nli"`:

| System | Verdict Acc | Macro-F1 | Mismatch P | Mismatch R | Mismatch F1 | Category Acc | FPR |
|---|---|---|---|---|---|---|---|
| `retrieval_plus_nli_baseline` (lexical/negation only) | 0.278 | 0.253 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `citeguard_without_attribute_alignment` | 0.278 | 0.253 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `citeguard_without_dual_verification` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| `full_citeguard` (with attribute alignment) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |

### Interpretation & Caveats

- Because the 36 synthetic pairs are short, controlled templates explicitly constructed around the 11 Slide 6 mismatch categories, the deterministic attribute aligner achieves 1.000 **on this synthetic sanity check** — this is **not** expected on noisy real-world prose without LLM/neural NLI assistance.
- The `retrieval_plus_nli_baseline` here uses the lightweight lexical/negation heuristic (`lexical_heuristic_nli`), not a fine-tuned DeBERTa NLI model.
- `direct_llm_baseline` is implemented in `modules/evaluation/baselines.py` and ready to run once a free-tier LLM API key is configured in `.env`.
- `full_citeguard` and `citeguard_without_dual_verification` show identical scores on single-passage synthetic pairs because dual verification requires genuinely independent secondary passages to reveal disagreements.

## 4. Official SciFact Real-Dataset Evaluation (COMPLETED OFFLINE)

**Source:** `https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz`
**Archive SHA-256:** `11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be`
**Dataset sizes:** 5,183 corpus abstracts · 809 `claims_train.jsonl` · **300 `claims_dev.jsonl` evaluated** · 300 unlabeled `claims_test.jsonl`
**Dev label distribution:** `SUPPORTED`: 124 · `CONTRADICTED`: 64 · `INSUFFICIENT_EVIDENCE` (`NOINFO`): 112
**Strict mapping:** Empty evidence (`NOINFO`) is mapped strictly to `INSUFFICIENT_EVIDENCE`, **never** `CONTRADICTED`.

Command: `.\.venv\Scripts\python.exe modules/evaluation/run_scifact.py`
Saved JSON: `data/evaluation/scifact_dev_evaluation.json`

### Retrieval Results (BM25+TF-IDF over all 5,183 abstracts, 188 claims w/ gold docs)

| Metric | Score |
|---|---|
| **Recall@1** | **0.6871** |
| **Recall@5** | **0.8586** |
| **Recall@10** | **0.9253** |

### Verdict Verification Results (300 Dev Claims, Offline — NO Neural NLI, NO LLM)

| System | Accuracy | Macro-P | Macro-R | Macro-F1 | SUPPORT F1 | CONTRADICT F1 | NOINFO F1 |
|---|---|---|---|---|---|---|---|
| `oracle_lexical_nli` | 0.3933 | 0.4713 | 0.3703 | 0.2989 | 0.1583 | 0.2041 | 0.5344 |
| `oracle_citeguard_attribute_alignment` | 0.3967 | 0.3918 | 0.3720 | **0.3625** | 0.4000 | 0.2222 | 0.4653 |
| `retrieved_top1_citeguard` (end-to-end) | **0.4833** | 0.4750 | 0.4768 | **0.4692** | 0.4749 | 0.3462 | 0.5867 |

### Honest Scientific Interpretation

- Pure-Python BM25+TF-IDF retrieval is strong on 4 GB RAM (**92.5% Recall@10** across 5,183 biomedical abstracts).
- Adding explicit scientific attribute alignment improved oracle Macro-F1 from **0.2989 → 0.3625** (+0.0636) and `SUPPORTED` F1 from **0.1583 → 0.4000**.
- Without a neural NLI model (e.g., DeBERTa) or an LLM contextual judge, deterministic rules plateau around **48.3% accuracy / 0.469 Macro-F1** on real biomedical prose — far below the `1.000` synthetic pilot sanity check. Future evaluation should add `direct_llm_baseline` and neural NLI on identical `claims_dev.jsonl` splits.

### Dataset Setup (Clean Checkout)

`data/benchmarks/scifact/` is gitignored. Re-download the official archive from `https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz`, extract into `data/benchmarks/scifact/`, and run `modules/evaluation/run_scifact.py`.

## 5. Leakage & Isolation Audit (Synthetic Benchmarks)

Automated test `tests/test_evaluation.py::test_benchmark_has_no_duplicate_ids_no_label_leakage_and_synthetic_flags` verified:
- All items in both pilot JSON files carry `is_synthetic: true`.
- Zero duplicate claim/example IDs within either benchmark.
- During `evaluate_mismatch_benchmark`, `verify_atomic_claim` receives **only** `atomic_claim_id` and `atomic_claim_text` (no `expected_verdict`, `expected_mismatch_category`, `gold_explanation`, `expected_attributes`, or `original_claim`).

## 6. Reproducing All Evaluations

```powershell
cd c:\Users\Dell\CiteGuard_Workspace\CiteGuard_Main
.\.venv\Scripts\python.exe modules/evaluation/run_evaluation.py   # synthetic pilots
.\.venv\Scripts\python.exe modules/evaluation/run_scifact.py      # real SciFact dev (300 claims)
.\.venv\Scripts\python.exe scripts/run_demo.py                    # reproducible end-to-end demo
```
