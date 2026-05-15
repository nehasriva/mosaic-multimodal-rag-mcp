from __future__ import annotations

import hashlib
from pathlib import Path

from mosaic.config import settings
from mosaic.handlers.base import BaseHandler
from mosaic.handlers.text import _chunk_text
from mosaic.models import Chunk

OFFICE_EXTENSIONS = {".docx", ".doc", ".pptx", ".ppt", ".xlsx", ".xls"}


def _extract_docx(path: Path) -> str:
    from docx import Document
    doc = Document(str(path))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            paragraphs.append(" | ".join(cells))
    return "\n\n".join(paragraphs)


def _extract_pptx(path: Path) -> str:
    from pptx import Presentation
    prs = Presentation(str(path))
    slides: list[str] = []
    for i, slide in enumerate(prs.slides, 1):
        lines: list[str] = [f"## Slide {i}"]
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    text = para.text.strip()
                    if text:
                        lines.append(text)
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                lines.append(f"[Notes: {notes}]")
        slides.append("\n".join(lines))
    return "\n\n".join(slides)


def _extract_xlsx(path: Path) -> str:
    from openpyxl import load_workbook
    wb = load_workbook(str(path), read_only=True, data_only=True)
    sheets: list[str] = []
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        rows: list[str] = [f"## Sheet: {sheet_name}"]
        row_count = 0
        for row in ws.iter_rows(values_only=True):
            if row_count >= settings.xlsx_max_rows:
                rows.append(f"[Truncated at {settings.xlsx_max_rows} rows]")
                break
            cells = [str(c) if c is not None else "" for c in row]
            if any(cells):
                rows.append(" | ".join(cells))
                row_count += 1
        sheets.append("\n".join(rows))
    wb.close()
    return "\n\n".join(sheets)


_EXTRACTORS = {
    ".docx": _extract_docx, ".doc": _extract_docx,
    ".pptx": _extract_pptx, ".ppt": _extract_pptx,
    ".xlsx": _extract_xlsx, ".xls": _extract_xlsx,
}


class OfficeHandler(BaseHandler):
    def can_handle(self, path: Path) -> bool:
        return path.suffix.lower() in OFFICE_EXTENSIONS

    def process(self, path: Path, file_hash: str, file_mtime: float) -> list[Chunk]:
        extractor = _EXTRACTORS[path.suffix.lower()]
        text = extractor(path)
        raw_chunks = _chunk_text(text)
        total = len(raw_chunks)
        chunks: list[Chunk] = []

        for i, (chunk_text, byte_offset) in enumerate(raw_chunks):
            embedding = self.embedder.embed_text(chunk_text)
            chunk_id = hashlib.md5(f"{path}:{i}:{file_hash}".encode()).hexdigest()
            chunks.append(Chunk(
                id=chunk_id,
                source=str(path),
                collection=self.collection,
                media_type="office",
                content=chunk_text,
                embedding=embedding,
                chunk_index=i,
                total_chunks=total,
                byte_offset=byte_offset,
                file_hash=file_hash,
                file_mtime=file_mtime,
            ))

        return chunks
