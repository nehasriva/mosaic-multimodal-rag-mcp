from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from mosaic.embeddings import GeminiEmbedder, GeminiVision
from mosaic.models import Chunk


class BaseHandler(ABC):
    def __init__(self, embedder: GeminiEmbedder, vision: GeminiVision, collection: str):
        self.embedder = embedder
        self.vision = vision
        self.collection = collection

    @abstractmethod
    def can_handle(self, path: Path) -> bool: ...

    @abstractmethod
    def process(self, path: Path, file_hash: str, file_mtime: float) -> list[Chunk]: ...
