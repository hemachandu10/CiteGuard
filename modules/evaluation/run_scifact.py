r"""Reproducible evaluation on the official SciFact dataset (claims_dev.jsonl).

Source: https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz
Never maps NOINFO (empty evidence) to CONTRADICTED.
Reports SUPPORT, CONTRADICT, and NOINFO separately + Recall@1/5/10.

Usage:
    .\.venv\Scripts\python.exe modules/evaluation/run_scifact.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import BENCHMARKS_DIR, EVALUATION_DIR
from modules.evaluation.metrics import classification_metrics, recall_at_k
from modules.evidence_retrieval.retriever import EvidenceRetriever
from modules.evidence_verification.nli_adapter import NLIAdapter
from modules.evidence_verification.verifier import verify_atomic_claim


SCIFACT_DIR = BENCHMARKS_DIR / "scifact" / "data"
ARCHIVE_PATH = BENCHMARKS_DIR / "scifact" / "data.tar.gz"
LABELS = ["SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _gold_label(claim: dict[str, Any]) -> tuple[str, set[str]]:
    """Map SciFact claim evidence strictly: SUPPORT -> SUPPORTED, CONTRADICT -> CONTRADICTED, empty -> INSUFFICIENT_EVIDENCE."""
    evidence = claim.get("evidence") or {}
    if not evidence:
        return "INSUFFICIENT_EVIDENCE", set()
    labels_found: set[str] = set()
    gold_docs: set[str] = set()
    for doc_id, entries in evidence.items():
        gold_docs.add(str(doc_id))
        for entry in entries or []:
            lbl = str(entry.get("label", "")).upper()
            if lbl == "SUPPORT":
                labels_found.add("SUPPORTED")
            elif lbl == "CONTRADICT":
                labels_found.add("CONTRADICTED")
    if "CONTRADICTED" in labels_found and "SUPPORTED" not in labels_found:
        return "CONTRADICTED", gold_docs
    if "SUPPORTED" in labels_found:
        return "SUPPORTED", gold_docs
    return "INSUFFICIENT_EVIDENCE", gold_docs


def _oracle_evidence_text(claim: dict[str, Any], corpus_by_id: dict[str, dict[str, Any]]) -> str:
    """Return gold rationale sentences for SUPPORT/CONTRADICT, or cited_doc abstracts for NOINFO."""
    evidence = claim.get("evidence") or {}
    snippets: list[str] = []
    if evidence:
        for doc_id, entries in evidence.items():
            doc = corpus_by_id.get(str(doc_id))
            if not doc:
                continue
            abs_sents = doc.get("abstract") or []
            seen_idx: set[int] = set()
            for entry in entries or []:
                for idx in entry.get("sentences") or []:
                    if isinstance(idx, int) and 0 <= idx < len(abs_sents) and idx not in seen_idx:
                        seen_idx.add(idx)
                        snippets.append(abs_sents[idx])
    if not snippets:
        for doc_id in (claim.get("cited_doc_ids") or [])[:2]:
            doc = corpus_by_id.get(str(doc_id))
            if doc and doc.get("abstract"):
                snippets.append(" ".join(doc["abstract"]))
    return " ".join(snippets)


def main() -> None:
    if not (SCIFACT_DIR / "corpus.jsonl").is_file() or not (SCIFACT_DIR / "claims_dev.jsonl").is_file():
        print("SciFact data not found at", SCIFACT_DIR)
        sys.exit(1)

    corpus = _load_jsonl(SCIFACT_DIR / "corpus.jsonl")
    claims_train = _load_jsonl(SCIFACT_DIR / "claims_train.jsonl")
    claims_dev = _load_jsonl(SCIFACT_DIR / "claims_dev.jsonl")
    claims_test = _load_jsonl(SCIFACT_DIR / "claims_test.jsonl")

    archive_sha256 = (
        hashlib.sha256(ARCHIVE_PATH.read_bytes()).hexdigest()
        if ARCHIVE_PATH.is_file()
        else None
    )

    corpus_by_id = {str(doc["doc_id"]): doc for doc in corpus}
    chunks = [
        {
            "chunk_id": f"scifact:{doc['doc_id']}",
            "paper_id": str(doc["doc_id"]),
            "page_number": None,
            "source_title": doc.get("title", ""),
            "text": f"{doc.get('title', '')}. {' '.join(doc.get('abstract') or [])}".strip(),
            "availability_level": "ABSTRACT_ONLY",
        }
        for doc in corpus
    ]

    print(f"Building BM25+TF-IDF index over {len(chunks)} SciFact abstracts...")
    retriever = EvidenceRetriever(chunks)
    adapter = NLIAdapter()

    y_true: list[str] = []
    oracle_nli_preds: list[str] = []
    oracle_cg_preds: list[str] = []
    retrieved_cg_preds: list[str] = []

    gold_doc_lists: list[set[str]] = []
    retrieved_doc_lists: list[list[str]] = []

    for claim in claims_dev:
        claim_text = str(claim.get("claim", ""))
        gold_lbl, gold_docs = _gold_label(claim)
        y_true.append(gold_lbl)

        # Retrieval over full SciFact corpus
        hits = retriever.search(claim_text, top_k=10)
        if gold_docs:
            gold_doc_lists.append(gold_docs)
            retrieved_doc_lists.append([str(h["paper_id"]) for h in hits])

        # 1. End-to-end retrieved top-1 + CiteGuard (no oracle)
        claim_obj = {"atomic_claim_id": f"SF{claim['id']}", "atomic_claim_text": claim_text}
        if hits:
            ret_res = verify_atomic_claim(claim_obj, hits[:1], nli_adapter=adapter, llm=None, use_attribute_alignment=True)
            retrieved_cg_preds.append(str(ret_res.get("verdict") or "INSUFFICIENT_EVIDENCE"))
        else:
            retrieved_cg_preds.append("INSUFFICIENT_EVIDENCE")

        # 2. Oracle evidence + lexical NLI baseline
        oracle_text = _oracle_evidence_text(claim, corpus_by_id)
        if oracle_text:
            oracle_nli_preds.append(str(adapter.predict(claim_text, oracle_text)["verdict"]))
            oracle_res = verify_atomic_claim(
                claim_obj,
                [{"text": oracle_text, "chunk_id": f"oracle:{claim['id']}", "page_number": None, "availability_level": "ABSTRACT_ONLY"}],
                nli_adapter=adapter,
                llm=None,
                use_attribute_alignment=True,
            )
            oracle_cg_preds.append(str(oracle_res.get("verdict") or "INSUFFICIENT_EVIDENCE"))
        else:
            oracle_nli_preds.append("INSUFFICIENT_EVIDENCE")
            oracle_cg_preds.append("INSUFFICIENT_EVIDENCE")

    label_dist = {lbl: y_true.count(lbl) for lbl in LABELS}
    results = {
        "dataset": {
            "name": "SciFact (official release/latest)",
            "source_url": "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz",
            "archive_sha256": archive_sha256,
            "corpus_docs": len(corpus),
            "claims_train": len(claims_train),
            "claims_dev_evaluated": len(claims_dev),
            "claims_test_unlabeled": len(claims_test),
            "dev_label_distribution": label_dist,
        },
        "retrieval_backend": retriever.backend,
        "nli_backend": adapter.backend,
        "note": "Evaluated completely offline using lightweight BM25+TF-IDF and deterministic lexical NLI + attribute alignment (NO neural NLI, NO LLM). NOINFO is mapped strictly to INSUFFICIENT_EVIDENCE, never CONTRADICTED.",
        "retrieval_metrics": {
            "evaluated_claims_with_gold_docs": len(gold_doc_lists),
            "recall_at_1": recall_at_k(gold_doc_lists, retrieved_doc_lists, k=1),
            "recall_at_5": recall_at_k(gold_doc_lists, retrieved_doc_lists, k=5),
            "recall_at_10": recall_at_k(gold_doc_lists, retrieved_doc_lists, k=10),
        },
        "systems": {
            "oracle_lexical_nli": classification_metrics(y_true, oracle_nli_preds, labels=LABELS),
            "oracle_citeguard_attribute_alignment": classification_metrics(y_true, oracle_cg_preds, labels=LABELS),
            "retrieved_top1_citeguard": classification_metrics(y_true, retrieved_cg_preds, labels=LABELS),
        },
    }

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EVALUATION_DIR / "scifact_dev_evaluation.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved SciFact evaluation to: {out_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
