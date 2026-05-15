"""Tests for text chunking logic — no API calls required."""

from mosaic.handlers.text import _chunk_text


def test_short_text_produces_one_chunk():
    text = "Hello world. This is a short document."
    chunks = _chunk_text(text)
    assert len(chunks) == 1
    assert chunks[0][0] == text.strip()
    assert chunks[0][1] == 0  # byte offset


def test_long_text_splits_into_multiple_chunks(monkeypatch):
    # Use a small chunk size to force splitting without giant strings
    import mosaic.config as cfg
    monkeypatch.setattr(cfg.settings, "text_chunk_size", 50)
    monkeypatch.setattr(cfg.settings, "text_chunk_overlap", 10)

    text = ("word " * 30).strip()  # 150 chars, well above 50
    chunks = _chunk_text(text)
    assert len(chunks) > 1


def test_chunks_have_overlap(monkeypatch):
    import mosaic.config as cfg
    monkeypatch.setattr(cfg.settings, "text_chunk_size", 60)
    monkeypatch.setattr(cfg.settings, "text_chunk_overlap", 20)

    # Two paragraphs
    text = ("alpha " * 15).strip() + "\n\n" + ("beta " * 15).strip()
    chunks = _chunk_text(text)
    assert len(chunks) >= 2
    # Second chunk should start before the end of the first
    assert chunks[1][1] < chunks[0][1] + 60


def test_paragraph_boundary_preferred(monkeypatch):
    import mosaic.config as cfg
    monkeypatch.setattr(cfg.settings, "text_chunk_size", 80)
    monkeypatch.setattr(cfg.settings, "text_chunk_overlap", 10)

    para1 = "a" * 40
    para2 = "b" * 40
    text = para1 + "\n\n" + para2
    chunks = _chunk_text(text)
    # Should split at the paragraph break, not mid-word
    assert all("\n\n" not in c[0] for c in chunks)


def test_empty_text_returns_no_chunks():
    assert _chunk_text("") == []
    assert _chunk_text("   \n\n   ") == []


def test_byte_offsets_are_non_decreasing():
    text = ("sentence. " * 50)
    chunks = _chunk_text(text)
    offsets = [c[1] for c in chunks]
    assert offsets == sorted(offsets)
