r"""Reproducible end-to-end demonstration of CiteGuard's four contributions.

Runs completely offline using a controlled synthetic fixture alongside the real
arXiv PDF (when present) and writes downloadable JSON/Markdown/HTML/PDF reports
to data/evaluation/demo_output/.

Usage:
    .\.venv\Scripts\python.exe scripts/run_demo.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import EVALUATION_DIR, UPLOADS_DIR
from modules.pdf_processing.pipeline import process_manuscript
from modules.pipeline import run_verification_pipeline
from modules.report_generation.reporter import (
    render_html_report,
    render_json_report,
    render_markdown_report,
    render_pdf_report,
)


def main() -> None:
    out_dir = EVALUATION_DIR / "demo_output"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Part A: Controlled synthetic Slide-5 demonstration (clearly labeled)
    sentence = (
        "Model X achieved 98% accuracy on 10,000 images "
        "and performed effectively across all skin tones [12]."
    )
    synthetic_stage2 = {
        "document": {"original_filename": "synthetic_slide5_demo.pdf", "page_count": 1, "metadata": {}},
        "sentences": [
            {"sentence_id": "S1", "text": sentence, "page_number": 2, "paragraph_id": "P3"},
            {"sentence_id": "S2", "text": "We believe this approach is promising.", "page_number": 2, "paragraph_id": "P4"},
            {"sentence_id": "S3", "text": "Drug A reduced mortality by 20% [99].", "page_number": 3, "paragraph_id": "P5"},
        ],
        "citations": [
            {"associated_sentence_id": "S1", "citation_marker": "[12]", "reference_ids": ["12"], "mapped_reference_ids": ["12"], "mapping_status": "mapped"},
            {"associated_sentence_id": "S3", "citation_marker": "[99]", "reference_ids": ["99"], "mapped_reference_ids": ["99"], "mapping_status": "mapped"},
        ],
        "references": [
            {"reference_id": "12", "authors": "Example Author", "publication_year": "2024", "title": "Model X Dermatology Study", "doi": None, "original_text": "[12] Example Author (2024)."},
            {"reference_id": "99", "authors": "Unavailable Author", "publication_year": "2025", "title": "Unreachable Paper", "doi": None, "original_text": "[99] Unavailable Author (2025)."},
        ],
        "publication_metadata": [],
    }
    controlled_evidence = {
        "12": {
            "title": "Model X Dermatology Study (Controlled Fixture)",
            "pages": [
                {
                    "page_number": 5,
                    "text": "Model X achieved 92% accuracy on 10,000 images. Skin-tone performance was not evaluated in this study.",
                }
            ],
        }
    }

    synthetic_stage2["verification"] = run_verification_pipeline(
        synthetic_stage2,
        provided_evidence_map=controlled_evidence,
        enable_dual_verification=True,
    )
    (out_dir / "synthetic_demo.json").write_bytes(render_json_report(synthetic_stage2))
    (out_dir / "synthetic_demo.md").write_text(render_markdown_report(synthetic_stage2), encoding="utf-8")
    (out_dir / "synthetic_demo.html").write_text(render_html_report(synthetic_stage2), encoding="utf-8")
    (out_dir / "synthetic_demo.pdf").write_bytes(render_pdf_report(synthetic_stage2))

    print("=== Controlled Synthetic Demo (NOT real scientific evidence) ===")
    print(json.dumps(synthetic_stage2["verification"]["summary"], indent=2))
    print("Citation aggregations:", json.dumps(synthetic_stage2["verification"]["citation_aggregations"], indent=2))

    # Part B: Real PDF extraction & mapping summary (if available)
    real_pdf = UPLOADS_DIR / "2612.14537v1_d2e89868.pdf"
    if real_pdf.is_file():
        s2_real = process_manuscript(real_pdf.read_bytes(), real_pdf.name)
        ver_real = run_verification_pipeline(s2_real, sentence_limit=30, max_claims_to_verify=30, allow_online_lookup=False)
        s2_real["verification"] = ver_real
        (out_dir / "real_pdf_offline_summary.md").write_text(render_markdown_report(s2_real), encoding="utf-8")
        print("\n=== Real PDF Offline Summary (2612.14537v1_d2e89868.pdf) ===")
        print(
            f"Citations: {len(s2_real['citations'])}, "
            f"Mapped: {sum(c['mapping_status'] == 'mapped' for c in s2_real['citations'])}, "
            f"Unresolved: {len(s2_real['unresolved_citations'])}, "
            f"References: {len(s2_real['references'])}"
        )
        print(json.dumps(ver_real["summary"], indent=2))
    print(f"\nDemo outputs written to: {out_dir}")


if __name__ == "__main__":
    main()
