from __future__ import annotations

import base64
from pathlib import Path
from typing import Optional

from google import genai
from google.genai import types
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from mosaic.config import settings
from mosaic.usage import UsageTracker


class GeminiEmbedder:
    """Wraps Gemini Embedding 2 with retry logic and usage tracking."""

    def __init__(self, tracker: Optional[UsageTracker] = None):
        self._client = genai.Client(api_key=settings.gemini_api_key)
        self._tracker = tracker

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=2, max=60),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def embed_text(self, text: str) -> list[float]:
        response = self._client.models.embed_content(
            model=settings.embed_model,
            contents=text,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=settings.embed_dimensions,
            ),
        )
        embedding = response.embeddings[0].values
        if self._tracker:
            # Use actual token count from usage metadata when available
            token_count = getattr(response, "usage_metadata", None)
            tokens = token_count.total_token_count if token_count else max(1, len(text.split()))
            self._tracker.track_embed(tokens)
        return list(embedding)

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=2, max=60),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def embed_media(self, text: str, media_path: Path, mime_type: str) -> list[float]:
        """Native multimodal embed: pairs text description with raw media bytes."""
        data = media_path.read_bytes()
        if len(data) > settings.max_multimodal_bytes:
            return self.embed_text(text)

        part = types.Part.from_bytes(data=data, mime_type=mime_type)
        response = self._client.models.embed_content(
            model=settings.embed_model,
            contents=types.Content(parts=[types.Part.from_text(text=text), part]),
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=settings.embed_dimensions,
            ),
        )
        embedding = response.embeddings[0].values
        if self._tracker:
            token_count = getattr(response, "usage_metadata", None)
            tokens = token_count.total_token_count if token_count else max(1, len(text.split()))
            self._tracker.track_embed(tokens)
        return list(embedding)

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=2, max=60),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def embed_query(self, query: str) -> list[float]:
        response = self._client.models.embed_content(
            model=settings.embed_model,
            contents=query,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=settings.embed_dimensions,
            ),
        )
        embedding = response.embeddings[0].values
        if self._tracker:
            token_count = getattr(response, "usage_metadata", None)
            tokens = token_count.total_token_count if token_count else max(1, len(query.split()))
            self._tracker.track_embed(tokens)
        return list(embedding)


class GeminiVision:
    """Wraps Gemini 2.5 Flash for media description and text extraction."""

    def __init__(self, tracker: Optional[UsageTracker] = None):
        self._client = genai.Client(api_key=settings.gemini_api_key)
        self._tracker = tracker

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=2, max=60),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def describe(self, prompt: str, media_path: Path, mime_type: str) -> str:
        data = media_path.read_bytes()
        part = types.Part.from_bytes(data=data, mime_type=mime_type)
        response = self._client.models.generate_content(
            model=settings.vision_model,
            contents=[types.Content(parts=[part, types.Part.from_text(text=prompt)])],
        )
        self._record_usage(response)
        return response.text.strip()

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=2, max=60),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def describe_bytes(self, prompt: str, data: bytes, mime_type: str) -> str:
        part = types.Part.from_bytes(data=data, mime_type=mime_type)
        response = self._client.models.generate_content(
            model=settings.vision_model,
            contents=[types.Content(parts=[part, types.Part.from_text(text=prompt)])],
        )
        self._record_usage(response)
        return response.text.strip()

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=2, max=60),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def extract_text(self, prompt: str) -> str:
        response = self._client.models.generate_content(
            model=settings.vision_model,
            contents=prompt,
        )
        self._record_usage(response)
        return response.text.strip()

    def _record_usage(self, response) -> None:
        if self._tracker and hasattr(response, "usage_metadata"):
            meta = response.usage_metadata
            self._tracker.track_vision(
                input_tokens=getattr(meta, "prompt_token_count", 0),
                output_tokens=getattr(meta, "candidates_token_count", 0),
            )
