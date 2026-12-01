"""Render the PDF documents of the corpus from their Markdown-like sources.

Run once after editing a file in corpus/pdf_sources/:
    uv run python scripts/build_pdfs.py

The generated PDFs are committed, so ingestion never needs fpdf2 (a dev-only dependency).
Sources use a tiny subset of Markdown: "# Title", numbered section headings ("2. Base rates"),
"- " bullets and plain paragraphs. Core PDF fonts only cover Latin characters, so sources
must stay ASCII.
"""

import json
import re
from datetime import UTC, datetime
from pathlib import Path

from fpdf import FPDF
from fpdf.enums import XPos, YPos

CORPUS = Path(__file__).resolve().parent.parent / "corpus"
NUMBERED_HEADING = re.compile(r"^\d+(\.\d+)*\.\s+\S")
# A fixed date keeps the PDF bytes stable, so rebuilding does not create a git diff.
FIXED_DATE = datetime(2026, 1, 1, tzinfo=UTC)


def render(source: Path, target: Path, title: str) -> None:
    pdf = FPDF(format="A4")
    pdf.set_title(title)
    pdf.set_subject("SYNTHETIC DOCUMENT - fictional carrier")
    pdf.set_creator("shipment-copilot scripts/build_pdfs.py")
    pdf.set_creation_date(FIXED_DATE)
    pdf.add_page()

    def line(text: str, style: str = "", size: int = 11, height: float = 6) -> None:
        pdf.set_font("helvetica", style=style, size=size)
        pdf.multi_cell(0, height, text, align="L", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    for raw in source.read_text(encoding="utf-8").splitlines():
        text = raw.strip()
        if not text:
            pdf.ln(2)
        elif text.startswith("# "):
            line(text[2:], style="B", size=16, height=9)
        elif text.startswith("SYNTHETIC DOCUMENT"):
            line(text, style="I", size=8, height=5)
        elif NUMBERED_HEADING.match(text):
            pdf.ln(2)
            line(text, style="B", size=12, height=7)
        elif text.startswith("- "):
            line("  * " + text[2:])
        else:
            line(text)

    target.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(target))


def main() -> None:
    manifest = json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))
    for doc in manifest["documents"]:
        if "pdf_source" in doc:
            render(CORPUS / doc["pdf_source"], CORPUS / doc["path"], doc["title"])
            print(f"built {doc['path']}")


if __name__ == "__main__":
    main()
