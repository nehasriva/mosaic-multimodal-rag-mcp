"""
Mosaic Multimodal RAG — MCP Server

Add to your Claude Code MCP config (~/.claude.json or project .mcp.json):

  {
    "mcpServers": {
      "mosaic": {
        "command": "python",
        "args": ["-m", "mosaic.server"],
        "env": { "GEMINI_API_KEY": "<your-key>" }
      }
    }
  }

Claude Code can then call mosaic_ingest, mosaic_query, mosaic_status,
mosaic_list_sources, mosaic_delete_source, and mosaic_list_collections.
"""

from pathlib import Path
from typing import Optional

from mcp.server.fastmcp import FastMCP

from mosaic.config import settings
from mosaic.db import MosaicDB
from mosaic.pipeline.ingest import run_ingest
from mosaic.pipeline.query import run_query
from mosaic.usage import UsageTracker

mcp = FastMCP(
    name="mosaic",
    instructions=(
        "Mosaic Multimodal RAG: ingest any file type (text, code, images, video, audio, PDF, "
        "Office docs) into a local knowledge base, then query it with natural language. "
        "Always ingest files before querying. Use the 'default' collection unless the user "
        "specifies another. Queries return ranked text excerpts with source file paths."
    ),
)


@mcp.tool()
def mosaic_ingest(
    path: str,
    collection: str = "default",
    force: bool = False,
    dry_run: bool = False,
) -> str:
    """
    Ingest a file or directory into the Mosaic knowledge base.

    Args:
        path: Absolute path to a file or directory to ingest.
        collection: Knowledge base collection name (default: "default").
        force: Re-ingest files even if already indexed.
        dry_run: Preview what would be ingested without making changes.

    Returns:
        Summary of ingestion results including counts and estimated cost.
    """
    p = Path(path)
    if not p.exists():
        return f"Error: path does not exist: {path}"

    stats = run_ingest(p, collection=collection, force=force, dry_run=dry_run)

    if dry_run:
        return f"Dry run complete. No changes made."

    lines = [
        f"Ingest complete for collection '{collection}':",
        f"  Ingested: {stats.ingested}",
        f"  Skipped:  {stats.skipped}",
        f"  Failed:   {stats.failed}",
    ]
    if stats.errors:
        lines.append("Errors:")
        for err in stats.errors[:5]:
            lines.append(f"  - {err}")
        if len(stats.errors) > 5:
            lines.append(f"  ... and {len(stats.errors) - 5} more")
    return "\n".join(lines)


@mcp.tool()
def mosaic_query(
    query: str,
    collection: str = "default",
    top_k: int = 5,
    similarity_threshold: float = 0.0,
    media_type: Optional[str] = None,
) -> str:
    """
    Query the Mosaic knowledge base with natural language.

    Args:
        query: Natural language question or search phrase.
        collection: Collection to search (default: "default").
        top_k: Maximum number of results to return (default: 5).
        similarity_threshold: Minimum similarity score 0.0–1.0 (default: 0.0).
        media_type: Filter by type: "text", "image", "video", "audio", "pdf", "office".

    Returns:
        Ranked results with content excerpts, similarity scores, and source file paths.
    """
    response = run_query(
        query,
        collection=collection,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
        media_type=media_type,
    )

    if not response.results:
        return f"No results found for: '{query}' in collection '{collection}'."

    lines = [f"Found {response.result_count} result(s) for: '{query}'\n"]
    for i, result in enumerate(response.results, 1):
        lines.append(f"--- Result {i} (similarity: {result.similarity}) ---")
        lines.append(f"Source: {result.source}")
        lines.append(f"Type:   {result.media_type}")
        if result.time_start is not None:
            lines.append(f"Time:   {result.time_start}s – {result.time_end}s")
        if result.page_number is not None:
            lines.append(f"Page:   {result.page_number}")
        lines.append(f"\n{result.content}\n")

    return "\n".join(lines)


@mcp.tool()
def mosaic_status(collection: str = "default") -> str:
    """
    Get stats for a Mosaic collection: total chunks, unique sources, and usage cost.

    Args:
        collection: Collection name (default: "default").
    """
    db = MosaicDB()
    stats = db.collection_stats(collection)
    tracker = UsageTracker(
        settings.usage_path,
        settings.embed_cost_per_million,
        settings.vision_input_cost_per_million,
        settings.vision_output_cost_per_million,
    )
    usage = tracker.summary()
    return (
        f"Collection '{collection}':\n"
        f"  Chunks:  {stats['chunks']}\n"
        f"  Sources: {stats['sources']}\n\n"
        f"Usage (all-time):\n"
        f"  Embed tokens:        {usage['total']['embed_tokens']:,}\n"
        f"  Vision input tokens: {usage['total']['vision_input_tokens']:,}\n"
        f"  Total cost:         ${usage['total_cost_usd']:.4f}\n"
    )


@mcp.tool()
def mosaic_list_sources(collection: str = "default") -> str:
    """
    List all ingested source files in a collection.

    Args:
        collection: Collection name (default: "default").
    """
    db = MosaicDB()
    sources = db.list_sources(collection)
    if not sources:
        return f"No sources ingested in collection '{collection}'."
    lines = [f"Sources in '{collection}' ({len(sources)} files):\n"]
    for s in sources:
        lines.append(f"  [{s['media_type']}] {s['source']}")
        lines.append(f"         chunks={s['chunks']}  ingested={s['ingested_at'][:10]}")
    return "\n".join(lines)


@mcp.tool()
def mosaic_delete_source(source: str, collection: str = "default") -> str:
    """
    Remove a source file's chunks from the knowledge base.

    Args:
        source: Absolute path of the source file to remove.
        collection: Collection name (default: "default").
    """
    db = MosaicDB()
    removed = db.delete_source(source, collection)
    if removed == 0:
        return f"Source not found in collection '{collection}': {source}"
    return f"Removed {removed} chunks for: {source}"


@mcp.tool()
def mosaic_list_collections() -> str:
    """List all Mosaic collections (knowledge bases)."""
    db = MosaicDB()
    names = db.list_collections()
    if not names:
        return "No collections found. Run mosaic_ingest to create one."
    lines = [f"Collections ({len(names)}):\n"]
    for name in names:
        stats = db.collection_stats(name)
        lines.append(f"  {name}: {stats['chunks']} chunks, {stats['sources']} sources")
    return "\n".join(lines)


def run() -> None:
    mcp.run()


if __name__ == "__main__":
    run()
