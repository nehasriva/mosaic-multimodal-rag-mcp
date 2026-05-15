from __future__ import annotations

import hashlib
import re
from pathlib import Path

from mosaic.handlers.base import BaseHandler
from mosaic.models import Chunk
from mosaic.prompts import PDF_PAGE_EXTRACT


class PdfHandler(BaseHandler):
    def can_handle(self, path: Path) -> bool:
        return path.suffix.lower() == ".pdf"

    def process(self, path: Path, file_hash: str, file_mtime: float) -> list[Chunk]:
        data = path.read_bytes()
        prompt = f"{PDF_PAGE_EXTRACT}\n\nExtract every page from this PDF document. Separate pages with the marker: === PAGE N === (where N is the page number)."

        raw = self.vision.describe_bytes(prompt, data, "application/pdf")
        pages = self._split_pages(raw)
        total = len(pages)
        chunks: list[Chunk] = []

        for page_num, page_text in pages:
            text = page_text.strip()
            if not text:
                continue
            embedding = self.embedder.embed_text(text)
            chunk_id = hashlib.md5(f"{path}:p{page_num}:{file_hash}".encode()).hexdigest()
            chunks.append(Chunk(
                id=chunk_id,
                source=str(path),
                collection=self.collection,
                media_type="pdf",
                content=text,
                embedding=embedding,
                chunk_index=page_num - 1,
                total_chunks=total,
                page_number=page_num,
                file_hash=file_hash,
                file_mtime=file_mtime,
            ))

        return chunks

    def _split_pages(self, text: str) -> list[tuple[int, str]]:
        pattern = re.compile(r"===\s*PAGE\s+(\d+)\s*===", re.IGNORECASE)
        parts = pattern.split(text)
        pages: list[tuple[int, str]] = []

        if len(parts) < 3:
            # Gemini didn't use page markers — treat whole doc as page 1
            return [(1, text)]

        # parts = [pre_text, page_num, content, page_num, content, ...]
        i = 1
        while i + 1 < len(parts):
            page_num = int(parts[i])
            content = parts[i + 1]
            pages.append((page_num, content))
            i += 2

        return pages if pages else [(1, text)]
