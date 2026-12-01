"""Two chunking strategies behind one interface, so the eval can compare them.

- FixedSizeChunker: windows of N words that overlap by M words. Ignores document structure.
- HeadingAwareChunker: one chunk per section, labelled with its heading path. A section that
  is too long is split with the same fixed-size windows, keeping its heading.

Sizes are counted in words (split on whitespace). Splitting on whitespace also normalises
newlines to spaces, so lists and tables are stored as one line of text. That is a trade-off:
simpler, deterministic chunk boundaries in exchange for slightly less readable chunks.
"""

import re
from dataclasses import dataclass
from typing import Protocol

from app.corpus import ParsedDocument


@dataclass(frozen=True)
class Chunk:
    ordinal: int  # position within the document for this strategy, starting at 0
    content: str
    heading: str | None  # heading path such as "Compensation" or "Claims > Time limit"


class Chunker(Protocol):
    name: str

    @property
    def config_id(self) -> str:
        """Identifies the chunker and its parameters. Part of the ingestion fingerprint, so
        changing a parameter re-chunks every document."""
        ...

    def chunk(self, doc: ParsedDocument) -> list[Chunk]: ...


def split_words(words: list[str], size: int, overlap: int) -> list[list[str]]:
    """Sliding windows of `size` words; each window starts `size - overlap` words after the last.

    The last window always ends at the final word, so nothing is dropped. It can be shorter
    than `size`.
    """
    if not words:
        return []
    step = size - overlap
    windows, start = [], 0
    while True:
        windows.append(words[start : start + size])
        if start + size >= len(words):
            return windows
        start += step


class FixedSizeChunker:
    name = "fixed"

    def __init__(self, size: int, overlap: int) -> None:
        if size <= 0 or not 0 <= overlap < size:
            raise ValueError("need size > 0 and 0 <= overlap < size")
        self.size, self.overlap = size, overlap

    @property
    def config_id(self) -> str:
        return f"fixed:size={self.size}:overlap={self.overlap}"

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        windows = split_words(doc.text.split(), self.size, self.overlap)
        return [Chunk(i, " ".join(w), None) for i, w in enumerate(windows)]


MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
# "2. Base rates" or "2.1. Weight bands". PDF text extraction loses Markdown markers, so the
# PDF sources use numbered headings. Applied to PDFs only: in Markdown, "1. Do this" is a list.
PDF_HEADING = re.compile(r"^(\d+(?:\.\d+)*)\.\s+\S")
MAX_HEADING_CHARS = 80  # a longer line is a wrapped sentence, not a heading


class HeadingAwareChunker:
    name = "heading"

    def __init__(self, max_size: int, overlap: int) -> None:
        self._fallback = FixedSizeChunker(max_size, overlap)

    @property
    def config_id(self) -> str:
        return f"heading:max={self._fallback.size}:overlap={self._fallback.overlap}"

    def _heading(self, line: str, fmt: str) -> tuple[int, str] | None:
        """Return (depth, text) if the line is a heading. Depth 0 is the document title."""
        stripped = line.strip()
        if fmt == "markdown":
            m = MD_HEADING.match(stripped)
            return (len(m.group(1)) - 1, m.group(2)) if m else None
        m = PDF_HEADING.match(stripped)
        if m and len(stripped) <= MAX_HEADING_CHARS:
            return (m.group(1).count(".") + 1, stripped)
        return None

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        sections: list[tuple[str | None, list[str]]] = []
        path: list[str] = []
        body: list[str] = []

        def close_section() -> None:
            if body:
                sections.append((" > ".join(path) or None, body.copy()))
                body.clear()

        for line in doc.text.splitlines():
            found = self._heading(line, doc.meta.format)
            if found is None:
                body.extend(line.split())
                continue
            close_section()
            depth, text = found
            # The title (depth 0) is stored on the document, so it is not part of the path.
            path = [] if depth == 0 else path[: depth - 1] + [text]
        close_section()

        chunks: list[Chunk] = []
        for heading, words in sections:
            for window in split_words(words, self._fallback.size, self._fallback.overlap):
                chunks.append(Chunk(len(chunks), " ".join(window), heading))
        return chunks


def get_chunker(name: str, size: int, overlap: int) -> Chunker:
    if name == "fixed":
        return FixedSizeChunker(size, overlap)
    if name == "heading":
        return HeadingAwareChunker(size, overlap)
    raise ValueError(f"unknown chunking strategy {name!r}")
