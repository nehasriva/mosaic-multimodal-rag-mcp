from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from mosaic.config import settings
from mosaic.db import MosaicDB
from mosaic.pipeline.ingest import run_ingest
from mosaic.pipeline.query import run_query
from mosaic.usage import UsageTracker

app = typer.Typer(
    name="mosaic",
    help="Mosaic Multimodal RAG — ingest anything, query everything.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def ingest(
    path: Path = typer.Argument(..., help="File or directory to ingest"),
    collection: str = typer.Option("default", "-c", help="Collection name"),
    force: bool = typer.Option(False, "-f", "--force", help="Re-ingest already-indexed files"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview without making changes"),
):
    """Ingest a file or directory into the knowledge base."""
    if not path.exists():
        console.print(f"[red]Path not found:[/red] {path}")
        raise typer.Exit(1)
    run_ingest(path, collection=collection, force=force, dry_run=dry_run)


@app.command()
def query(
    question: str = typer.Argument(..., help="Natural language query"),
    collection: str = typer.Option("default", "-c", help="Collection to search"),
    top_k: int = typer.Option(settings.default_top_k, "-k", help="Number of results"),
    threshold: float = typer.Option(0.0, "-t", help="Minimum similarity threshold"),
    media_type: Optional[str] = typer.Option(None, "--type", help="Filter: text/image/video/audio/pdf/office"),
    output_json: bool = typer.Option(False, "--json", help="Output raw JSON"),
):
    """Query the knowledge base with natural language."""
    response = run_query(
        question,
        collection=collection,
        top_k=top_k,
        similarity_threshold=threshold,
        media_type=media_type,
    )

    if output_json:
        console.print(response.model_dump_json(indent=2))
        return

    if not response.results:
        console.print(f"[yellow]No results found.[/yellow] Try a lower --threshold or different query.")
        return

    console.print(f"\n[bold]Query:[/bold] {response.query}")
    console.print(f"[dim]Collection: {response.collection} | Results: {response.result_count}[/dim]\n")

    for i, r in enumerate(response.results, 1):
        console.rule(f"[cyan]Result {i}[/cyan] — similarity: {r.similarity}")
        console.print(f"[bold]Source:[/bold] {r.source}  [dim][{r.media_type}][/dim]")
        if r.time_start is not None:
            console.print(f"[bold]Time:[/bold] {r.time_start}s – {r.time_end}s")
        if r.page_number is not None:
            console.print(f"[bold]Page:[/bold] {r.page_number}")
        console.print()
        console.print(r.content[:1200] + ("…" if len(r.content) > 1200 else ""))
        console.print()


@app.command()
def status(
    collection: str = typer.Option("default", "-c", help="Collection name"),
):
    """Show collection stats and usage."""
    db = MosaicDB()
    stats = db.collection_stats(collection)
    tracker = UsageTracker(
        settings.usage_path,
        settings.embed_cost_per_million,
        settings.vision_input_cost_per_million,
        settings.vision_output_cost_per_million,
    )
    usage = tracker.summary()

    table = Table(title=f"Collection: {collection}", show_header=False)
    table.add_column("Key", style="bold")
    table.add_column("Value")
    table.add_row("Chunks", str(stats["chunks"]))
    table.add_row("Sources", str(stats["sources"]))
    table.add_row("Embed tokens (total)", f"{usage['total']['embed_tokens']:,}")
    table.add_row("Vision tokens (total)", f"{usage['total']['vision_input_tokens']:,}")
    table.add_row("Total cost (USD)", f"${usage['total_cost_usd']:.4f}")
    console.print(table)


@app.command("list")
def list_sources(
    collection: str = typer.Option("default", "-c", help="Collection name"),
):
    """List all ingested sources in a collection."""
    db = MosaicDB()
    sources = db.list_sources(collection)
    if not sources:
        console.print(f"[yellow]No sources found in collection '{collection}'.[/yellow]")
        return

    table = Table(title=f"Sources in '{collection}'", show_lines=True)
    table.add_column("Type", style="cyan", no_wrap=True)
    table.add_column("Source", style="white")
    table.add_column("Chunks", justify="right")
    table.add_column("Ingested", style="dim")
    for s in sources:
        table.add_row(s["media_type"], s["source"], str(s["chunks"]), s["ingested_at"][:10])
    console.print(table)


@app.command()
def collections():
    """List all collections."""
    db = MosaicDB()
    names = db.list_collections()
    if not names:
        console.print("[yellow]No collections found.[/yellow]")
        return
    table = Table(title="Collections")
    table.add_column("Name", style="cyan")
    table.add_column("Chunks", justify="right")
    table.add_column("Sources", justify="right")
    for name in names:
        s = db.collection_stats(name)
        table.add_row(name, str(s["chunks"]), str(s["sources"]))
    console.print(table)


@app.command()
def delete(
    source: str = typer.Argument(..., help="Absolute path of source to remove"),
    collection: str = typer.Option("default", "-c", help="Collection name"),
):
    """Remove a source file's chunks from the knowledge base."""
    db = MosaicDB()
    removed = db.delete_source(source, collection)
    if removed == 0:
        console.print(f"[yellow]Source not found in '{collection}':[/yellow] {source}")
    else:
        console.print(f"[green]Removed {removed} chunks for:[/green] {source}")


@app.command()
def reset(
    collection: Optional[str] = typer.Option(None, "-c", help="Drop one collection (omit to drop all)"),
    confirm: bool = typer.Option(False, "--confirm", help="Required to execute"),
):
    """Drop a collection or all data. Requires --confirm."""
    if not confirm:
        console.print("[red]Safety check:[/red] pass --confirm to proceed.")
        raise typer.Exit(1)
    db = MosaicDB()
    if collection:
        db.drop_collection(collection)
        console.print(f"[green]Dropped collection:[/green] {collection}")
    else:
        for name in db.list_collections():
            db.drop_collection(name)
        console.print("[green]All collections dropped.[/green]")


@app.command()
def usage(
    output_json: bool = typer.Option(False, "--json"),
    reset: bool = typer.Option(False, "--reset", help="Reset usage counters"),
):
    """Show API usage and estimated cost."""
    tracker = UsageTracker(
        settings.usage_path,
        settings.embed_cost_per_million,
        settings.vision_input_cost_per_million,
        settings.vision_output_cost_per_million,
    )
    if reset:
        tracker.reset()
        console.print("[green]Usage reset.[/green]")
        return
    summary = tracker.summary()
    if output_json:
        console.print(json.dumps(summary, indent=2))
    else:
        table = Table(title="Usage Summary", show_header=False)
        table.add_column("Metric", style="bold")
        table.add_column("Value")
        t = summary["total"]
        table.add_row("Embed tokens", f"{t['embed_tokens']:,}")
        table.add_row("Vision input tokens", f"{t['vision_input_tokens']:,}")
        table.add_row("Vision output tokens", f"{t['vision_output_tokens']:,}")
        table.add_row("API calls", str(t["api_calls"]))
        table.add_row("Total cost (USD)", f"${summary['total_cost_usd']:.4f}")
        console.print(table)


if __name__ == "__main__":
    app()
