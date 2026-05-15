from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

from mosaic.config import settings
from mosaic.handlers.base import BaseHandler
from mosaic.models import Chunk
from mosaic.prompts import AUDIO_DESCRIBE

AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".opus", ".wma"}

MIME_TYPES = {
    ".mp3": "audio/mpeg", ".wav": "audio/wav", ".m4a": "audio/mp4",
    ".ogg": "audio/ogg", ".flac": "audio/flac", ".aac": "audio/aac",
    ".opus": "audio/opus", ".wma": "audio/x-ms-wma",
}


def _ffprobe_duration(path: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, timeout=30,
    )
    try:
        return float(result.stdout.strip())
    except ValueError:
        return 0.0


def _ffmpeg_extract_chunk(src: Path, start: float, duration: float, dest: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-ss", str(start), "-i", str(src),
         "-t", str(duration), "-acodec", "copy", str(dest)],
        capture_output=True, check=True, timeout=60,
    )


class AudioHandler(BaseHandler):
    def can_handle(self, path: Path) -> bool:
        return path.suffix.lower() in AUDIO_EXTENSIONS

    def process(self, path: Path, file_hash: str, file_mtime: float) -> list[Chunk]:
        duration = _ffprobe_duration(path)
        mime = MIME_TYPES.get(path.suffix.lower(), "audio/mpeg")
        chunk_secs = settings.audio_chunk_seconds
        overlap_secs = settings.audio_overlap_seconds

        if duration <= chunk_secs:
            return self._process_single(path, file_hash, file_mtime, mime, 0.0, duration)

        starts: list[float] = []
        t = 0.0
        while t < duration:
            starts.append(t)
            t += chunk_secs - overlap_secs

        total = len(starts)
        chunks: list[Chunk] = []
        chunk_dir = settings.media_path / file_hash
        chunk_dir.mkdir(parents=True, exist_ok=True)

        for i, start in enumerate(starts):
            end = min(start + chunk_secs, duration)
            chunk_path = chunk_dir / f"a{i:04d}{path.suffix}"
            _ffmpeg_extract_chunk(path, start, chunk_secs, chunk_path)

            description = self._describe(chunk_path, mime, start, end)
            embedding = self.embedder.embed_media(description, chunk_path, mime) \
                if chunk_path.stat().st_size <= settings.max_multimodal_bytes \
                else self.embedder.embed_text(description)

            chunk_id = hashlib.md5(f"{path}:{i}:{file_hash}".encode()).hexdigest()
            chunks.append(Chunk(
                id=chunk_id,
                source=str(path),
                collection=self.collection,
                media_type="audio",
                content=description,
                embedding=embedding,
                chunk_index=i,
                total_chunks=total,
                time_start=round(start, 2),
                time_end=round(end, 2),
                chunk_path=str(chunk_path),
                file_hash=file_hash,
                file_mtime=file_mtime,
            ))

        return chunks

    def _process_single(self, path: Path, file_hash: str, file_mtime: float,
                        mime: str, start: float, end: float) -> list[Chunk]:
        description = self._describe(path, mime, start, end)
        size = path.stat().st_size
        embedding = self.embedder.embed_media(description, path, mime) \
            if size <= settings.max_multimodal_bytes \
            else self.embedder.embed_text(description)
        chunk_id = hashlib.md5(f"{path}:0:{file_hash}".encode()).hexdigest()
        return [Chunk(
            id=chunk_id,
            source=str(path),
            collection=self.collection,
            media_type="audio",
            content=description,
            embedding=embedding,
            chunk_index=0,
            total_chunks=1,
            time_start=round(start, 2),
            time_end=round(end, 2),
            file_hash=file_hash,
            file_mtime=file_mtime,
        )]

    def _describe(self, path: Path, mime: str, start: float, end: float) -> str:
        time_ctx = f"[{start:.1f}s – {end:.1f}s] "
        try:
            return time_ctx + self.vision.describe(AUDIO_DESCRIBE, path, mime)
        except Exception:
            return f"{time_ctx}Audio segment (description unavailable)."
