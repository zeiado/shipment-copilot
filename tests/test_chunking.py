from pathlib import Path

import pytest

from app.chunking import FixedSizeChunker, HeadingAwareChunker, split_words
from app.corpus import DocumentMeta, ParsedDocument


def make_doc(text: str, fmt: str = "md") -> ParsedDocument:
    meta = DocumentMeta(
        doc_id="t",
        title="Test",
        path=Path(f"t.{fmt}"),
        tenant_id="public",
        access_level="public",
    )
    return ParsedDocument(meta=meta, text=text, has_banner=True)


WORDS = [f"w{i}" for i in range(25)]


def test_windows_overlap_by_exactly_the_overlap():
    windows = split_words(WORDS, size=10, overlap=3)
    for prev, nxt in zip(windows, windows[1:], strict=False):
        assert prev[-3:] == nxt[:3]


def test_windows_cover_every_word_in_order():
    windows = split_words(WORDS, size=10, overlap=3)
    rebuilt = windows[0] + [w for win in windows[1:] for w in win[3:]]
    assert rebuilt == WORDS
    assert windows[-1][-1] == WORDS[-1]


def test_no_tail_window_when_text_fits_exactly():
    assert split_words(WORDS[:10], size=10, overlap=3) == [WORDS[:10]]
    assert split_words([], size=10, overlap=3) == []


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (10, 10), (10, -1)])
def test_invalid_parameters_are_rejected(size, overlap):
    with pytest.raises(ValueError):
        FixedSizeChunker(size, overlap)


def test_fixed_chunker_ignores_structure():
    chunks = FixedSizeChunker(5, 1).chunk(make_doc("## A\none two three\n## B\nfour five six"))
    assert all(c.heading is None for c in chunks)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


MARKDOWN = """# Title

Intro words.

## Claims

### Time limit

Report within 7 days.

1. This numbered line is a list item, not a heading.

## Compensation

Up to 100 EUR.
"""


def test_heading_chunker_builds_heading_paths():
    chunks = HeadingAwareChunker(50, 10).chunk(make_doc(MARKDOWN))
    assert [c.heading for c in chunks] == [None, "Claims > Time limit", "Compensation"]
    assert chunks[1].content.startswith("Report within 7 days. 1. This numbered line")
    assert [c.ordinal for c in chunks] == [0, 1, 2]


def test_heading_chunker_splits_long_sections_and_keeps_heading():
    long_section = "## Long\n" + " ".join(WORDS)
    chunks = HeadingAwareChunker(10, 3).chunk(make_doc(long_section))
    assert len(chunks) == 4
    assert {c.heading for c in chunks} == {"Long"}


def test_heading_chunker_uses_numbered_headings_for_pdf():
    text = "1. Scope\nApplies to all.\n2. Base rates\n2.1. Light parcels\n3.10 EUR each.\n"
    chunks = HeadingAwareChunker(50, 10).chunk(make_doc(text, fmt="pdf"))
    assert [c.heading for c in chunks] == ["1. Scope", "2. Base rates > 2.1. Light parcels"]
    # "3.10 EUR each." starts with a number but has no "N. " pattern, so it is body text.
    assert chunks[1].content == "3.10 EUR each."
