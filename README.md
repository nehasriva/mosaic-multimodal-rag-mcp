# mosaic

**Multimodal RAG · MCP Server**

A local knowledge base for any file type, exposed via the Model Context Protocol so Claude Code can query it directly.

---

```
                        ┌──────────────────────────────────────────┐
                        │              MOSAIC                      │
                        │                                          │
   text · code ────────►│                                          │
   images ─────────────►│  type    →  Flash    →  Gemini    →  ┌──┤
   video · audio ───────│  router     describes    Embedding   │  │
   PDF · Office ────────►│            (if media)    2 (3072d)   │  │
                        │                           multimodal  │  │
                        │                                       ▼  │
                        │                                  LanceDB │
                        │                               (local, no │
                        │                                  server) │
                        │                                       │  │
   Claude Code ────MCP──►│  mosaic_query                        │  │
   CLI ─────────────────►│      embed → vector+FTS search ◄─────┘  │
                        │      filter → deduplicate                │
                        │      return ranked text + source paths   │
                        └──────────────────────────────────────────┘
```

---

## Use cases

The common thread: your knowledge already exists across video, audio, images, and docs. Mosaic lets you query all of it at once.

**Online courses and lectures**
You have the video recordings, the slide decks, and your own notes, all in different formats. Ingest the whole folder and query across all three simultaneously. A question about a concept pulls from wherever the answer actually lives, whether that's a spoken explanation in the video or a diagram on a slide.

```bash
mosaic ingest ~/courses/system-design/ -c course
mosaic query "how does consistent hashing handle node failures?" -c course
# might return: a transcript excerpt from lecture-4.mp4 AND the relevant slide from week3.pdf
```

**Obsidian vaults with mixed media**
Most Obsidian-based RAG tools only search markdown. If your vault has embedded images, annotated PDFs, or voice memos alongside your notes, those get ignored. Mosaic indexes everything, so a query surfaces the diagram you sketched, the PDF you annotated, and the note you wrote, not just the note.

```bash
mosaic ingest ~/obsidian-vault/ -c vault
mosaic query "what did I think about event sourcing?" -c vault
```

**Podcast and video backlog**
Search a library of audio/video files the same way you'd search text. Useful for podcast archives, recorded interviews, or conference talks you've saved but never fully watched.

```bash
mosaic ingest ~/podcasts/ -c pods
mosaic query "conversations about founder mental health" -c pods
# returns timestamped excerpts, not just filenames
```

**Research papers with figures**
Standard PDF RAG loses all the information in charts, diagrams, and figures. Mosaic runs each page through Gemini Flash, which describes the visuals along with the text, so a query about a methodology can surface a figure that explains it even if the caption doesn't.

```bash
mosaic ingest ~/papers/ -c research
mosaic query "papers that compare attention mechanisms visually" -c research
```

---

## Get started

```bash
git clone https://github.com/yourusername/mosaic-multimodal-rag
cd mosaic-multimodal-rag
./setup.sh
```

Ingest something, then ask about it:

```bash
mosaic ingest ~/Documents/project/
mosaic query "how does the retry logic work?"
```

---

## MCP Setup

This is the primary way to use Mosaic. Add it to your Claude Code config once, and Claude can search your knowledge base without any manual intervention.

**Project-level:** create `.mcp.json` in your repo root:

```json
{
  "mcpServers": {
    "mosaic": {
      "command": "python",
      "args": ["-m", "mosaic.server"],
      "env": { "GEMINI_API_KEY": "your-key-here" }
    }
  }
}
```

**Global:** add to `~/.claude.json` to use across all projects:

```json
{
  "mcpServers": {
    "mosaic": {
      "command": "/path/to/.venv/bin/python",
      "args": ["-m", "mosaic.server"],
      "env": { "GEMINI_API_KEY": "your-key-here" }
    }
  }
}
```

Claude Code will have access to six tools: `mosaic_ingest`, `mosaic_query`, `mosaic_status`, `mosaic_list_sources`, `mosaic_delete_source`, `mosaic_list_collections`.

Try: *"Ingest my notes folder and tell me what I wrote about the auth redesign."*

---

## What gets ingested

**Text & Code:** 30+ extensions (`.py`, `.ts`, `.go`, `.md`, `.yaml`, ...). Paragraph-aware chunking with configurable overlap.

**Images** (`.png`, `.jpg`, `.webp`, `.gif`): Gemini 2.5 Flash produces a dense retrieval-optimized description. The embedding pairs the description with the raw image bytes using Gemini Embedding 2's native multimodal input, so visual semantics are captured alongside text.

**Video** (`.mp4`, `.mov`, `.mkv`, `.webm`): FFmpeg splits into overlapping chunks. Each chunk is described by Flash (or falls back to audio-only for large files). The description and video bytes are embedded together.

**Audio** (`.mp3`, `.wav`, `.m4a`, `.flac`): FFmpeg splits, Flash transcribes with speaker context and summary. Embedded with the raw audio.

**PDF:** Flash extracts text per page, preserving headings, tables, and figure captions. Each page becomes a separate chunk.

**Office docs** (`.docx`, `.pptx`, `.xlsx`): Extracted locally with no API calls. Speaker notes, cell data, and table structure included.

---

## CLI reference

```bash
# Ingest
mosaic ingest <path>                  # file or directory (recursive)
mosaic ingest <path> -c <collection>  # named collection
mosaic ingest <path> --force          # re-ingest already-indexed files
mosaic ingest <path> --dry-run        # preview: what would change?

# Query
mosaic query "<question>"
mosaic query "<question>" -k 10 -t 0.5
mosaic query "<question>" --type image
mosaic query "<question>" --json

# Manage
mosaic collections
mosaic list [-c <collection>]
mosaic status
mosaic delete <source-path>
mosaic reset --confirm
mosaic usage [--reset]
```

---

## Query result shape

```json
{
  "query": "what was the decision on the database migration?",
  "collection": "default",
  "result_count": 3,
  "source_files": ["/notes/q3-meeting.mp4", "/docs/adr-014.md"],
  "results": [
    {
      "content": "The team agreed to defer the migration until the new auth service...",
      "similarity": 0.81,
      "source": "/notes/q3-meeting.mp4",
      "media_type": "video",
      "time_start": 742.0,
      "time_end": 862.0,
      "chunk_path": "/path/to/chunk.mp4"
    }
  ]
}
```

---

## Configuration

All settings are environment variables (prefix `MOSAIC_`). Only `GEMINI_API_KEY` is required.

| Variable | Default | |
|---|---|---|
| `GEMINI_API_KEY` | (required) | |
| `MOSAIC_TEXT_CHUNK_SIZE` | `4000` | chars |
| `MOSAIC_TEXT_CHUNK_OVERLAP` | `400` | chars |
| `MOSAIC_VIDEO_CHUNK_SECONDS` | `120` | seconds |
| `MOSAIC_VIDEO_OVERLAP_SECONDS` | `30` | seconds |
| `MOSAIC_AUDIO_CHUNK_SECONDS` | `60` | seconds |
| `MOSAIC_XLSX_MAX_ROWS` | `1000` | rows per sheet |
| `MOSAIC_DATA_DIR` | `~/.mosaic` | LanceDB + chunk cache |

---

## Stack

| | |
|---|---|
| **Vector DB** | [LanceDB](https://lancedb.github.io/lancedb/) 0.30: embedded, no server, hybrid vector + FTS index |
| **Embeddings** | [Gemini Embedding 2](https://ai.google.dev/gemini-api/docs/embeddings): 3072-dim, natively multimodal |
| **Vision / Audio** | [Gemini 2.5 Flash](https://ai.google.dev/gemini-api/docs/models/gemini-2.5-flash) |
| **MCP** | [FastMCP](https://github.com/modelcontextprotocol/python-sdk) 1.27 |
| **Config** | Pydantic Settings v2: env vars, `.env` file, all defaults in one schema |
| **Retries** | Tenacity: exponential backoff on every API call |

Data stays local. The only outbound calls are to the Gemini API.

---

## Requirements

- Python 3.10+
- Gemini API key ([get one free](https://aistudio.google.com/app/apikey))
- FFmpeg for video/audio (`brew install ffmpeg`)

---

MIT License
