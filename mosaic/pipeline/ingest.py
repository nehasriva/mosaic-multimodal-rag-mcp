from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from mosaic.config import settings
from mosaic.db import MosaicDB
from mosaic.embeddings import GeminiEmbedder, GeminiVision
from mosaic.handlers import (
    TextHandler, ImageHandler, VideoHandler,
    AudioHandler, PdfHandler, OfficeHandler,
)
from mosaic.handlers.base import BaseHandler
from mosaic.models import IngestStats
from mosaic.usage import UsageTracker

console = Console()

SKIP_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", "env",
    "dist", "build", ".next", ".nuxt", "vendor", ".idea", ".vscode",
    "coverage", ".pytest_cache", ".mypy_cache",
}

SKIP_FILES = {
    ".ds_store", "package-lock.json", "yarn.lock", "pnpm-lock.yaml",
    "thumbs.db", ".gitignore", ".gitkeep",
}


def _file_hash(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _should_skip(path: Path, max_bytes: int) -> Optional[str]:
    if path.name.lower() in SKIP_FILES:
        return "junk file"
    if path.stat().st_size == 0:
        return "empty"
    if path.stat().st_size > max_bytes:
        return f"too large (>{max_bytes // 1024 // 1024}MB)"
    return None


def _collect_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    files: list[Path] = []
    for p in root.rglob("*"):
        if p.is_file() and not any(part in SKIP_DIRS for part in p.parts):
            files.append(p)
    return sorted(files)


def run_ingest(
    path: Path,
    collection: str,
    force: bool = False,
    dry_run: bool = False,
) -> IngestStats:
    settings.ensure_dirs()
    tracker = UsageTracker(
        settings.usage_path,
        settings.embed_cost_per_million,
        settings.vision_input_cost_per_million,
        settings.vision_output_cost_per_million,
    )
    embedder = GeminiEmbedder(tracker)
    vision = GeminiVision(tracker)
    db = MosaicDB()

    handlers: list[BaseHandler] = [
        ImageHandler(embedder, vision, collection),
        VideoHandler(embedder, vision, collection),
        AudioHandler(embedder, vision, collection),
        PdfHandler(embedder, vision, collection),
        OfficeHandler(embedder, vision, collection),
        TextHandler(embedder, vision, collection),  # last: catch-all for text-like files
    ]

    files = _collect_files(path)
    stats = IngestStats()

    # Dry-run: just report what would happen
    if dry_run:
        already = sum(1 for f in files if db.source_exists(str(f), collection))
        console.print(f"[bold]Dry run:[/bold] {len(files)} files found, "
                      f"{already} already indexed, {len(files) - already} would ingest.")
        return stats

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Ingesting...", total=len(files))

        for file_path in files:
            progress.update(task, description=f"[cyan]{file_path.name}[/cyan]")

            # Size-based skip
            size_limit = _size_limit_for(file_path)
            reason = _should_skip(file_path, size_limit)
            if reason:
                stats.skipped += 1
                progress.advance(task)
                continue

            fhash = _file_hash(file_path)
            fmtime = file_path.stat().st_mtime

            # Skip if already indexed and not forcing
            if not force and db.source_exists(str(file_path), collection):
                stats.skipped += 1
                progress.advance(task)
                continue

            handler = next((h for h in handlers if h.can_handle(file_path)), None)
            if handler is None:
                stats.skipped += 1
                progress.advance(task)
                continue

            try:
                chunks = handler.process(file_path, fhash, fmtime)
                db.upsert_batch(chunks)
                stats.ingested += 1
                console.print(f"  [green]✓[/green] {file_path.name} ({len(chunks)} chunks)")
            except Exception as e:
                stats.failed += 1
                stats.errors.append(f"{file_path}: {e}")
                console.print(f"  [red]✗[/red] {file_path.name}: {e}")

            progress.advance(task)

    # Build indexes after ingest
    try:
        db.ensure_indexes(collection)
    except Exception:
        pass

    tracker.flush()
    cost = tracker.session_cost()
    console.print(
        f"\n[bold]Done.[/bold] ingested={stats.ingested} "
        f"skipped={stats.skipped} failed={stats.failed} "
        f"cost≈${cost:.4f}"
    )
    return stats


def _size_limit_for(path: Path) -> int:
    suffix = path.suffix.lower()
    from mosaic.handlers.image import IMAGE_EXTENSIONS
    from mosaic.handlers.video import VIDEO_EXTENSIONS
    from mosaic.handlers.audio import AUDIO_EXTENSIONS
    from mosaic.handlers.office import OFFICE_EXTENSIONS

    if suffix in IMAGE_EXTENSIONS:
        return settings.max_image_bytes
    if suffix in VIDEO_EXTENSIONS or suffix in AUDIO_EXTENSIONS or suffix in OFFICE_EXTENSIONS:
        return settings.max_doc_bytes
    return settings.max_text_bytes
