from __future__ import annotations

from typing import Optional

from mosaic.config import settings
from mosaic.db import MosaicDB
from mosaic.embeddings import GeminiEmbedder
from mosaic.models import QueryResponse, QueryResult
from mosaic.usage import UsageTracker


def _deduplicate(results: list[QueryResult], threshold: float) -> list[QueryResult]:
    """Remove near-duplicate results by word-set overlap."""
    seen: list[set] = []
    unique: list[QueryResult] = []
    for result in results:
        words = set(result.content.lower().split())
        if not any(
            len(words & prev) / max(len(words | prev), 1) >= threshold
            for prev in seen
        ):
            unique.append(result)
            seen.append(words)
    return unique


def run_query(
    query: str,
    collection: str,
    top_k: int = settings.default_top_k,
    similarity_threshold: float = settings.default_similarity_threshold,
    media_type: Optional[str] = None,
) -> QueryResponse:
    tracker = UsageTracker(
        settings.usage_path,
        settings.embed_cost_per_million,
        settings.vision_input_cost_per_million,
        settings.vision_output_cost_per_million,
    )
    embedder = GeminiEmbedder(tracker)
    db = MosaicDB()

    query_vec = embedder.embed_query(query)
    raw = db.query(query_vec, collection, top_k=top_k * 3, media_type=media_type)

    filtered = [r for r in raw if r.similarity >= similarity_threshold]
    deduped = _deduplicate(filtered, settings.dedup_overlap_ratio)
    final = deduped[:top_k]

    tracker.flush()

    return QueryResponse(
        query=query,
        collection=collection,
        result_count=len(final),
        source_files=sorted({r.source for r in final}),
        results=final,
    )
