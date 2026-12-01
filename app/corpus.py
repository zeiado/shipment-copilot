"""Load the corpus manifest and turn each listed file into plain text.

The manifest (corpus/manifest.json) is the single source of document metadata. Files that are
not listed are never ingested, so a stray file can't leak into retrieval with missing or wrong
tenant tags.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pypdf import PdfReader

CORPUS_DIR = Path(__file__).resolve().parent.parent / "corpus"
BANNER_PREFIX = "SYNTHETIC DOCUMENT"

AccessLevel = Literal["public", "customer", "internal"]
TENANTS = ("public", "brightleaf", "halvard")
ACCESS_LEVELS = ("public", "customer", "internal")


@dataclass(frozen=True)
class DocumentMeta:
    doc_id: str
    title: str
    path: Path  # absolute path to the file
    tenant_id: str
    access_level: AccessLevel
    contains_injection: bool = False

    @property
    def format(self) -> Literal["markdown", "pdf"]:
        return "pdf" if self.path.suffix.lower() == ".pdf" else "markdown"


@dataclass(frozen=True)
class ParsedDocument:
    meta: DocumentMeta
    text: str  # banner removed, ready to chunk
    has_banner: bool


def load_manifest(corpus_dir: Path = CORPUS_DIR) -> list[DocumentMeta]:
    data = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    docs = []
    for entry in data["documents"]:
        if entry["tenant_id"] not in TENANTS:
            raise ValueError(f"{entry['doc_id']}: unknown tenant {entry['tenant_id']!r}")
        if entry["access_level"] not in ACCESS_LEVELS:
            raise ValueError(f"{entry['doc_id']}: unknown access level {entry['access_level']!r}")
        docs.append(
            DocumentMeta(
                doc_id=entry["doc_id"],
                title=entry["title"],
                path=corpus_dir / entry["path"],
                tenant_id=entry["tenant_id"],
                access_level=entry["access_level"],
                contains_injection=entry.get("contains_injection", False),
            )
        )
    return docs


def read_raw_text(meta: DocumentMeta) -> str:
    if meta.format == "pdf":
        reader = PdfReader(meta.path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return meta.path.read_text(encoding="utf-8")


def parse(meta: DocumentMeta) -> ParsedDocument:
    """Read a file and strip the synthetic banner, which is file marking, not content.

    Left in, the banner would become a chunk in every document and match nothing useful.
    For PDFs we also drop the first line when it repeats the title: PDF text extraction loses
    the "# " marker, and the title is stored separately anyway.
    """
    lines = read_raw_text(meta).splitlines()
    kept, has_banner = [], False
    for line in lines:
        if line.lstrip("> ").startswith(BANNER_PREFIX):
            has_banner = True
            continue
        kept.append(line)
    if meta.format == "pdf" and kept and kept[0].strip() == meta.title:
        kept = kept[1:]
    return ParsedDocument(meta=meta, text="\n".join(kept).strip(), has_banner=has_banner)
