from __future__ import annotations

import hashlib
from pathlib import Path

from mosaic.config import settings
from mosaic.handlers.base import BaseHandler
from mosaic.models import Chunk

TEXT_EXTENSIONS = {
    ".txt", ".md", ".rst", ".py", ".js", ".ts", ".jsx", ".tsx",
    ".java", ".c", ".cpp", ".h", ".hpp", ".cs", ".go", ".rs",
    ".rb", ".php", ".swift", ".kt", ".scala", ".sh", ".bash",
    ".zsh", ".fish", ".yaml", ".yml", ".toml", ".json", ".xml",
    ".html", ".css", ".scss", ".sql", ".r", ".m", ".lua", ".vim",
    ".tf", ".hcl", ".proto", ".graphql", ".env",
}


def _chunk_text(text: str) -> list[tuple[str, int]]:
    """Yield (chunk_text, byte_offset) respecting paragraph boundaries."""
    size = settings.text_chunk_size
    overlap = settings.text_chunk_overlap
    chunks: list[tuple[str, int]] = []
    start = 0

    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # prefer a paragraph boundary
            boundary = text.rfind("\n\n", start, end)
            if boundary == -1 or boundary <= start + overlap:
                # fall back to newline
                boundary = text.rfind("\n", start, end)
            if boundary > start + overlap:
                end = boundary + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append((chunk, start))
        start = end - overlap if end < len(text) else len(text)

    return chunks


class TextHandler(BaseHandler):
    def can_handle(self, path: Path) -> bool:
        return path.suffix.lower() in TEXT_EXTENSIONS

    def process(self, path: Path, file_hash: str, file_mtime: float) -> list[Chunk]:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            text = path.read_bytes().decode("latin-1", errors="replace")

        raw_chunks = _chunk_text(text)
        total = len(raw_chunks)
        chunks: list[Chunk] = []

        for i, (chunk_text, byte_offset) in enumerate(raw_chunks):
            chunk_id = hashlib.md5(f"{path}:{i}:{file_hash}".encode()).hexdigest()
            embedding = self.embedder.embed_text(chunk_text)
            chunks.append(Chunk(
                id=chunk_id,
                source=str(path),
                collection=self.collection,
                media_type="text",
                content=chunk_text,
                embedding=embedding,
                chunk_index=i,
                total_chunks=total,
                byte_offset=byte_offset,
                file_hash=file_hash,
                file_mtime=file_mtime,
            ))

        return chunks
