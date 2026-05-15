"""
Integration tests: ingest a real text file, query it back.
All Gemini API calls are mocked — no API key required.
LanceDB writes to a temp directory.
"""

import pytest
from pathlib import Path
from unittest.mock import patch

from mosaic.models import IngestStats
from tests.conftest import FAKE_EMBEDDING


@pytest.fixture
def tmp_mosaic(tmp_path, monkeypatch):
    """Redirect all Mosaic storage to a temp directory."""
    import mosaic.config as cfg
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    monkeypatch.setattr(cfg.settings, "gemini_api_key", "test-key")
    cfg.settings.ensure_dirs()
    return tmp_path


@pytest.fixture
def sample_text_file(tmp_path):
    p = tmp_path / "notes.md"
    p.write_text(
        "# Project Notes\n\n"
        "The authentication service uses JWT tokens with a 24-hour expiry.\n\n"
        "Refresh tokens are stored in Redis with a 30-day TTL.\n\n"
        "Token rotation happens on every refresh call to prevent replay attacks.\n"
    )
    return p


def test_ingest_text_file_produces_chunks(tmp_mosaic, sample_text_file):
    with (
        patch("mosaic.embeddings.GeminiEmbedder.embed_text", return_value=FAKE_EMBEDDING),
        patch("mosaic.embeddings.GeminiEmbedder.embed_query", return_value=FAKE_EMBEDDING),
    ):
        from mosaic.pipeline.ingest import run_ingest
        stats = run_ingest(sample_text_file, collection="test")

    assert stats.ingested == 1
    assert stats.failed == 0


def test_ingest_skips_already_indexed_file(tmp_mosaic, sample_text_file):
    with patch("mosaic.embeddings.GeminiEmbedder.embed_text", return_value=FAKE_EMBEDDING):
        from mosaic.pipeline.ingest import run_ingest
        run_ingest(sample_text_file, collection="test")
        stats = run_ingest(sample_text_file, collection="test")

    assert stats.skipped == 1
    assert stats.ingested == 0


def test_force_flag_re_ingests(tmp_mosaic, sample_text_file):
    with patch("mosaic.embeddings.GeminiEmbedder.embed_text", return_value=FAKE_EMBEDDING):
        from mosaic.pipeline.ingest import run_ingest
        run_ingest(sample_text_file, collection="test")
        stats = run_ingest(sample_text_file, collection="test", force=True)

    assert stats.ingested == 1


def test_query_returns_results_after_ingest(tmp_mosaic, sample_text_file):
    with (
        patch("mosaic.embeddings.GeminiEmbedder.embed_text", return_value=FAKE_EMBEDDING),
        patch("mosaic.embeddings.GeminiEmbedder.embed_query", return_value=FAKE_EMBEDDING),
    ):
        from mosaic.pipeline.ingest import run_ingest
        from mosaic.pipeline.query import run_query

        run_ingest(sample_text_file, collection="test")
        response = run_query("how do JWT tokens work?", collection="test")

    assert response.result_count > 0
    assert str(sample_text_file) in response.source_files
    assert all(r.media_type == "text" for r in response.results)


def test_query_empty_collection_returns_no_results(tmp_mosaic):
    with patch("mosaic.embeddings.GeminiEmbedder.embed_query", return_value=FAKE_EMBEDDING):
        from mosaic.pipeline.query import run_query
        response = run_query("anything", collection="nonexistent")

    assert response.result_count == 0
    assert response.results == []


def test_delete_source_removes_chunks(tmp_mosaic, sample_text_file):
    with (
        patch("mosaic.embeddings.GeminiEmbedder.embed_text", return_value=FAKE_EMBEDDING),
        patch("mosaic.embeddings.GeminiEmbedder.embed_query", return_value=FAKE_EMBEDDING),
    ):
        from mosaic.pipeline.ingest import run_ingest
        from mosaic.pipeline.query import run_query
        from mosaic.db import MosaicDB

        run_ingest(sample_text_file, collection="test")
        db = MosaicDB()
        removed = db.delete_source(str(sample_text_file), "test")
        response = run_query("JWT tokens", collection="test")

    assert removed > 0
    assert response.result_count == 0


def test_dry_run_makes_no_changes(tmp_mosaic, sample_text_file):
    with patch("mosaic.embeddings.GeminiEmbedder.embed_text", return_value=FAKE_EMBEDDING):
        from mosaic.pipeline.ingest import run_ingest
        from mosaic.db import MosaicDB

        run_ingest(sample_text_file, collection="test", dry_run=True)
        db = MosaicDB()
        stats = db.collection_stats("test")

    assert stats["chunks"] == 0


def test_ingest_directory_with_multiple_files(tmp_mosaic, tmp_path):
    for i in range(3):
        (tmp_path / f"doc{i}.txt").write_text(f"Document {i} content about topic {i}. " * 5)

    with patch("mosaic.embeddings.GeminiEmbedder.embed_text", return_value=FAKE_EMBEDDING):
        from mosaic.pipeline.ingest import run_ingest
        stats = run_ingest(tmp_path, collection="test")

    assert stats.ingested == 3
    assert stats.failed == 0
