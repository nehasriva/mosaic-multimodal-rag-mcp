from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MOSAIC_", env_file=".env", extra="ignore")

    # API
    gemini_api_key: str = Field(alias="GEMINI_API_KEY", default="")

    # Models
    embed_model: str = "gemini-embedding-2"
    vision_model: str = "gemini-2.5-flash"
    embed_dimensions: int = 3072

    # Storage
    data_dir: Path = Path.home() / ".mosaic"

    # Chunking
    text_chunk_size: int = 4000
    text_chunk_overlap: int = 400
    video_chunk_seconds: int = 120
    video_overlap_seconds: int = 30
    audio_chunk_seconds: int = 60
    audio_overlap_seconds: int = 10

    # Retrieval
    default_top_k: int = 5
    default_similarity_threshold: float = 0.0
    dedup_overlap_ratio: float = 0.85

    # Limits
    max_text_bytes: int = 10 * 1024 * 1024       # 10 MB
    max_image_bytes: int = 50 * 1024 * 1024      # 50 MB
    max_doc_bytes: int = 100 * 1024 * 1024       # 100 MB
    max_multimodal_bytes: int = 20 * 1024 * 1024 # 20 MB inline limit
    xlsx_max_rows: int = 1000

    # Cost estimates (USD per 1M tokens, May 2026)
    embed_cost_per_million: float = 0.20
    vision_input_cost_per_million: float = 0.30
    vision_output_cost_per_million: float = 2.50

    @property
    def db_path(self) -> Path:
        return self.data_dir / "lancedb"

    @property
    def media_path(self) -> Path:
        return self.data_dir / "media"

    @property
    def usage_path(self) -> Path:
        return self.data_dir / "usage.json"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.mkdir(parents=True, exist_ok=True)
        self.media_path.mkdir(parents=True, exist_ok=True)


settings = Settings()
