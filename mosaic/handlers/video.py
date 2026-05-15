from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

from mosaic.config import settings
from mosaic.handlers.base import BaseHandler
from mosaic.models import Chunk
from mosaic.prompts import VIDEO_DESCRIBE, AUDIO_DESCRIBE

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".flv"}

MIME_TYPES = {
    ".mp4": "video/mp4", ".mov": "video/quicktime", ".avi": "video/x-msvideo",
    ".mkv": "video/x-matroska", ".webm": "video/webm", ".m4v": "video/mp4",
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
         "-t", str(duration), "-c", "copy", str(dest)],
        capture_output=True, check=True, timeout=120,
    )


def _ffmpeg_extract_audio(src: Path, dest: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(src), "-vn",
         "-acodec", "libmp3lame", "-q:a", "4", str(dest)],
        capture_output=True, check=True, timeout=120,
    )


class VideoHandler(BaseHandler):
    def can_handle(self, path: Path) -> bool:
        return path.suffix.lower() in VIDEO_EXTENSIONS

    def process(self, path: Path, file_hash: str, file_mtime: float) -> list[Chunk]:
        duration = _ffprobe_duration(path)
        chunk_secs = settings.video_chunk_seconds
        overlap_secs = settings.video_overlap_seconds
        mime = MIME_TYPES.get(path.suffix.lower(), "video/mp4")

        starts: list[float] = []
        t = 0.0
        while t < duration:
            starts.append(t)
            t += chunk_secs - overlap_secs
        if not starts:
            starts = [0.0]

        total = len(starts)
        chunks: list[Chunk] = []
        chunk_dir = settings.media_path / file_hash
        chunk_dir.mkdir(parents=True, exist_ok=True)

        for i, start in enumerate(starts):
            end = min(start + chunk_secs, duration)
            chunk_path = chunk_dir / f"v{i:04d}.mp4"

            _ffmpeg_extract_chunk(path, start, chunk_secs, chunk_path)
            chunk_size = chunk_path.stat().st_size

            description = self._describe_chunk(chunk_path, chunk_size, mime, start, end)
            embedding = self.embedder.embed_media(description, chunk_path, mime) \
                if chunk_size <= settings.max_multimodal_bytes \
                else self.embedder.embed_text(description)

            chunk_id = hashlib.md5(f"{path}:{i}:{file_hash}".encode()).hexdigest()
            chunks.append(Chunk(
                id=chunk_id,
                source=str(path),
                collection=self.collection,
                media_type="video",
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

    def _describe_chunk(self, chunk_path: Path, size: int, mime: str, start: float, end: float) -> str:
        time_ctx = f"[{start:.1f}s – {end:.1f}s] "
        if size <= settings.max_multimodal_bytes:
            try:
                return time_ctx + self.vision.describe(VIDEO_DESCRIBE, chunk_path, mime)
            except Exception:
                pass
        # fall back to audio description
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            audio_path = Path(tmp.name)
        try:
            _ffmpeg_extract_audio(chunk_path, audio_path)
            return time_ctx + self.vision.describe(AUDIO_DESCRIBE, audio_path, "audio/mpeg")
        except Exception:
            return f"{time_ctx}Video segment (description unavailable)."
        finally:
            if audio_path.exists():
                audio_path.unlink()
