"""Tests for Pydantic models and LanceDB schema."""

import pyarrow as pa
from mosaic.models import Chunk, QueryResult, QueryResponse, IngestStats, make_lance_schema


def _make_chunk(**kwargs) -> Chunk:
    defaults = dict(
        id="abc123",
        source="/data/file.txt",
        collection="default",
        media_type="text",
        content="some content",
        embedding=[0.1] * 3072,
        chunk_index=0,
        total_chunks=1,
        file_hash="deadbeef",
        file_mtime=1234567890.0,
    )
    return Chunk(**{**defaults, **kwargs})


def test_chunk_roundtrip():
    chunk = _make_chunk()
    dumped = chunk.model_dump()
    restored = Chunk(**dumped)
    assert restored.id == chunk.id
    assert restored.embedding == chunk.embedding


def test_chunk_optional_fields_default_none():
    chunk = _make_chunk()
    assert chunk.time_start is None
    assert chunk.time_end is None
    assert chunk.page_number is None
    assert chunk.chunk_path is None
    assert chunk.byte_offset is None


def test_chunk_video_fields():
    chunk = _make_chunk(media_type="video", time_start=60.0, time_end=120.0, chunk_path="/tmp/chunk.mp4")
    assert chunk.time_start == 60.0
    assert chunk.time_end == 120.0
    assert chunk.chunk_path == "/tmp/chunk.mp4"


def test_chunk_pdf_fields():
    chunk = _make_chunk(media_type="pdf", page_number=3)
    assert chunk.page_number == 3


def test_lance_schema_matches_chunk_fields():
    schema = make_lance_schema(3072)
    field_names = {f.name for f in schema}
    chunk_fields = set(Chunk.model_fields.keys())
    assert chunk_fields == field_names


def test_lance_schema_embedding_dimension():
    schema = make_lance_schema(3072)
    embed_field = schema.field("embedding")
    assert isinstance(embed_field.type, pa.FixedSizeListType)
    assert embed_field.type.list_size == 3072


def test_query_response_source_files_unique():
    results = [
        QueryResult(content="a", similarity=0.9, source="/f1.txt", media_type="text", chunk_index=0, total_chunks=2),
        QueryResult(content="b", similarity=0.8, source="/f1.txt", media_type="text", chunk_index=1, total_chunks=2),
        QueryResult(content="c", similarity=0.7, source="/f2.txt", media_type="text", chunk_index=0, total_chunks=1),
    ]
    response = QueryResponse(query="test", collection="default", result_count=3, source_files=["/f1.txt", "/f2.txt"], results=results)
    assert len(response.source_files) == 2


def test_ingest_stats_defaults():
    stats = IngestStats()
    assert stats.ingested == 0
    assert stats.skipped == 0
    assert stats.failed == 0
    assert stats.errors == []
