"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


# Core support articles corresponding to OptiBot's primary FAQ topics
# (including the mandatory "How do I add a YouTube video?" sanity-check topic).
CORE_ARTICLE_IDS: tuple[int, ...] = (
    360051014713,    # How to Use YouTube with OptiSigns
    360060202914,    # How to use YouTube Channel with OptiSigns
    1500002131621,   # How to use YouTube Live with OptiSigns
    18823504383891,  # Getting Started with OptiSigns
    360017964153,    # How to Use Weather Apps in OptiSigns
    360026559573,    # How to Create and Use the Split Screen App
    28295104605843,  # How to Create & Use Playlists
    39080869746067,  # Handle OAuth Authentication using API Gateway Pre-request Configuration
)


@dataclass(frozen=True)
class Settings:
    """Typed runtime settings."""

    zendesk_base_url: str
    max_articles: int
    output_dir: Path
    manifest_path: Path
    gemini_api_key: str
    gemini_model: str
    vector_store_display_name: str

    @classmethod
    def from_env(cls) -> "Settings":
        # Support both GEMINI_API_KEY and generic API_KEY (for `docker run -e API_KEY=... main.py`)
        api_key = (
            os.getenv("GEMINI_API_KEY", "").strip()
            or os.getenv("GOOGLE_API_KEY", "").strip()
            or os.getenv("API_KEY", "").strip()
        )
        max_articles = int(os.getenv("MAX_ARTICLES", "40"))
        if max_articles < 30:
            max_articles = 30

        return cls(
            zendesk_base_url=os.getenv("ZENDESK_BASE_URL", "https://support.optisigns.com").rstrip("/"),
            max_articles=max_articles,
            output_dir=Path(os.getenv("OUTPUT_DIR", "data/articles")),
            manifest_path=Path(os.getenv("MANIFEST_PATH", "data/manifest.json")),
            gemini_api_key=api_key,
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
            vector_store_display_name=os.getenv(
                "VECTOR_STORE_DISPLAY_NAME", "optibot-knowledge-base"
            ).strip(),
        )
