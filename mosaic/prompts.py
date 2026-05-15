"""
All Gemini prompts in one place. Tuned for dense, factual, retrieval-optimized output.
"""

IMAGE_DESCRIBE = """\
Describe this image for semantic search retrieval. Be dense and factual.

Include:
- Main subjects, objects, and their spatial relationships
- Any visible text — transcribe it verbatim
- Colors, textures, materials if distinctive
- For charts/graphs: axis labels, data trends, key values
- For diagrams/UI: component names, layout, state indicators
- For code screenshots: language, function/class names, key logic
- Mood or setting only if clearly relevant to meaning

Format: 2–4 tight paragraphs. No preamble ("This image shows..."). Start directly with content.\
"""

VIDEO_DESCRIBE = """\
Describe this video segment for semantic search retrieval.

Include:
- Events and actions in chronological order
- Spoken dialogue or narration — quote key phrases verbatim
- On-screen text — transcribe verbatim
- Scene setting, people, objects, and what they do
- For tutorials/demos: the steps being demonstrated
- For presentations: slide titles, bullet points, speaker's key claims
- For meetings/interviews: topics discussed, questions asked, decisions made

Format: Dense factual paragraphs. No preamble. Focus on retrievable facts, not cinematography.\
"""

AUDIO_DESCRIBE = """\
Transcribe and describe this audio segment for semantic search retrieval.

Include:
- Full verbatim transcription of all speech (use [inaudible] for unclear parts)
- Speaker identification if distinguishable (Speaker 1, Speaker 2, or by name if stated)
- Key topics, questions, decisions, and action items mentioned
- Non-speech audio if meaningful (music genre, sound effects that signal context)

Format:
TRANSCRIPT:
[verbatim transcript here]

SUMMARY:
[2–3 sentences covering topic, key points, and any decisions or action items]\
"""

PDF_PAGE_EXTRACT = """\
Extract all content from this PDF page for semantic search indexing.

Include:
- All body text, exactly as written — do not paraphrase
- Headings with their level (use # ## ### notation)
- Table contents (use markdown table format)
- Figure/image captions verbatim
- Footnotes and annotations
- Mathematical expressions in readable LaTeX or plain-text form
- Page headers/footers if they contain meaningful metadata

Format: Preserve document structure using markdown. No commentary or wrapping text.\
"""

OFFICE_DESCRIBE = """\
Extract all content from this document for semantic search indexing.

Include:
- All text content exactly as written
- Structural markers (slide titles, section headings, sheet names)
- Table and cell data
- Speaker notes if present
- Any formulas (show both formula and computed result if visible)

Format: Use markdown structure. Label each section/slide/sheet clearly.\
"""

INGEST_FALLBACK = """\
This file could not be processed as {media_type}.
Describe any content you can infer from the file metadata: name={filename}, size={size_bytes} bytes.
Be brief — 1 sentence maximum.\
"""
