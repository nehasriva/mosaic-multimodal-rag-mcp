from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional
import pyarrow as pa
from pydantic import BaseModel, Field


MediaType = Literal["text", "image", "video", "audio", "pdf", "office"]


class Chunk(BaseModel):
    id: str
    source: str
    collection: str
    media_type: MediaType
    content: str                        # text description or extracted text
    embedding: list[float]
    chunk_index: int = 0
    total_chunks: int = 1
    byte_offset: Optional[int] = None   # text chunks
    time_start: Optional[float] = None  # video/audio
    time_end: Optional[float] = None
    page_number: Optional[int] = None   # pdf/office
    chunk_path: Optional[str] = None    # path to FFmpeg-sliced media chunk
    file_hash: str = ""
    file_mtime: float = 0.0
    ingested_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


# LanceDB Arrow schema (mirrors Chunk fields, embedding as fixed-size list)
def make_lance_schema(embed_dim: int) -> pa.Schema:
    return pa.schema([
        pa.field("id", pa.string()),
        pa.field("source", pa.string()),
        pa.field("collection", pa.string()),
        pa.field("media_type", pa.string()),
        pa.field("content", pa.string()),
        pa.field("embedding", pa.list_(pa.float32(), embed_dim)),
        pa.field("chunk_index", pa.int32()),
        pa.field("total_chunks", pa.int32()),
        pa.field("byte_offset", pa.int64(), nullable=True),
        pa.field("time_start", pa.float64(), nullable=True),
        pa.field("time_end", pa.float64(), nullable=True),
        pa.field("page_number", pa.int32(), nullable=True),
        pa.field("chunk_path", pa.string(), nullable=True),
        pa.field("file_hash", pa.string()),
        pa.field("file_mtime", pa.float64()),
        pa.field("ingested_at", pa.string()),
    ])


class QueryResult(BaseModel):
    content: str
    similarity: float
    source: str
    media_type: MediaType
    chunk_index: int
    total_chunks: int
    time_start: Optional[float] = None
    time_end: Optional[float] = None
    page_number: Optional[int] = None
    chunk_path: Optional[str] = None


class QueryResponse(BaseModel):
    query: str
    collection: str
    result_count: int
    source_files: list[str]
    results: list[QueryResult]


class IngestStats(BaseModel):
    ingested: int = 0
    skipped: int = 0
    failed: int = 0
    errors: list[str] = Field(default_factory=list)
