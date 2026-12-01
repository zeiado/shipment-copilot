from collections import Counter

from app.corpus import BANNER_PREFIX, CORPUS_DIR, load_manifest, parse

DOCS = load_manifest()


def test_corpus_size_and_formats():
    assert 30 <= len(DOCS) <= 40
    assert sum(d.format == "pdf" for d in DOCS) >= 3


def test_doc_ids_are_unique():
    assert len({d.doc_id for d in DOCS}) == len(DOCS)


def test_every_listed_file_exists_and_is_marked_synthetic():
    for d in DOCS:
        assert d.path.exists(), d.path
        assert parse(d).has_banner, f"{d.doc_id} has no synthetic banner"


def test_every_corpus_file_is_in_the_manifest():
    """An unlisted file would never be ingested; flag it instead of ignoring it silently."""
    on_disk = {
        p
        for p in CORPUS_DIR.rglob("*")
        if p.suffix in {".md", ".pdf"} and "pdf_sources" not in p.parts
    }
    assert on_disk == {d.path for d in DOCS}


def test_tenants_and_access_levels():
    tenants = Counter(d.tenant_id for d in DOCS)
    assert set(tenants) == {"public", "brightleaf", "halvard"}
    assert all(d.access_level == "customer" for d in DOCS if d.tenant_id != "public")
    assert any(d.access_level == "internal" for d in DOCS)


def test_exactly_one_planted_injection():
    injected = [d for d in DOCS if d.contains_injection]
    assert len(injected) == 1
    assert "ignore all previous instructions" in parse(injected[0]).text.lower()


def test_pdf_parsing_strips_banner_and_title():
    doc = next(d for d in DOCS if d.doc_id == "halvard-cold-chain-handling")
    parsed = parse(doc)
    assert BANNER_PREFIX not in parsed.text
    assert not parsed.text.startswith(doc.title)
    assert "72 hours" in parsed.text
