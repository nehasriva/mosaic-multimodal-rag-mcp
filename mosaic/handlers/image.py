from __future__ import annotations

import hashlib
from pathlib import Path

from mosaic.handlers.base import BaseHandler
from mosaic.models import Chunk
from mosaic.prompts import IMAGE_DESCRIBE

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff", ".tif"}

MIME_TYPES = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".webp": "image/webp", ".gif": "image/gif", ".bmp": "image/bmp",
    ".tiff": "image/tiff", ".tif": "image/tiff",
}


class ImageHandler(BaseHandler):
    def can_handle(self, path: Path) -> bool:
        return path.suffix.lower() in IMAGE_EXTENSIONS

    def process(self, path: Path, file_hash: str, file_mtime: float) -> list[Chunk]:
        mime = MIME_TYPES.get(path.suffix.lower(), "image/jpeg")
        description = self.vision.describe(IMAGE_DESCRIBE, path, mime)
        # Native multimodal embed: semantic image content + description text together
        embedding = self.embedder.embed_media(description, path, mime)
        chunk_id = hashlib.md5(f"{path}:0:{file_hash}".encode()).hexdigest()

        return [Chunk(
            id=chunk_id,
            source=str(path),
            collection=self.collection,
            media_type="image",
            content=description,
            embedding=embedding,
            chunk_index=0,
            total_chunks=1,
            file_hash=file_hash,
            file_mtime=file_mtime,
        )]
