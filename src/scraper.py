"""Zendesk Help Center scraper and Markdown exporter for support.optisigns.com."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.config import CORE_ARTICLE_IDS, Settings
from src.markdown_cleaner import (
    compute_content_hash,
    format_article_markdown,
    html_to_clean_markdown,
    slugify_article,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScrapedArticle:
    """Normalized representation of a scraped Zendesk article."""

    article_id: int
    title: str
    slug: str
    html_url: str
    updated_at: str
    content_hash: str
    markdown_content: str
    file_path: Path


class ZendeskScraper:
    """Fetches support articles via Zendesk Help Center API and converts them to Markdown."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.session = self._build_session()

    @staticmethod
    def _build_session() -> requests.Session:
        session = requests.Session()
        retry = Retry(
            total=4,
            backoff_factor=1.0,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        session.headers.update(
            {
                "Accept": "application/json",
                "User-Agent": "KnowledgeBaseSyncBot/1.0 (+https://support.optisigns.com)",
            }
        )
        return session

    def fetch_article_by_id(self, article_id: int) -> dict[str, Any] | None:
        """Fetch a single Zendesk Help Center article by ID."""
        url = f"{self.settings.zendesk_base_url}/api/v2/help_center/en-us/articles/{article_id}.json"
        try:
            resp = self.session.get(url, timeout=20)
            if resp.status_code == 404:
                logger.warning("Core article %s not found (404), skipping.", article_id)
                return None
            resp.raise_for_status()
            article = resp.json().get("article")
            if article and not article.get("draft", False) and article.get("body"):
                return article
        except requests.RequestException as exc:
            logger.warning("Failed to fetch core article %s: %s", article_id, exc)
        return None

    def fetch_recent_articles(self, limit: int) -> list[dict[str, Any]]:
        """Fetch recently updated public articles from Zendesk Help Center API."""
        collected: list[dict[str, Any]] = []
        per_page = min(max(limit, 50), 100)
        url: str | None = (
            f"{self.settings.zendesk_base_url}/api/v2/help_center/en-us/articles.json"
            f"?per_page={per_page}&sort_by=updated_at&sort_order=desc"
        )

        while url and len(collected) < limit:
            resp = self.session.get(url, timeout=25)
            resp.raise_for_status()
            payload = resp.json()
            for article in payload.get("articles", []):
                if article.get("draft", False) or not article.get("body"):
                    continue
                collected.append(article)
                if len(collected) >= limit:
                    break
            url = payload.get("next_page")

        return collected

    def scrape_and_save(self) -> list[ScrapedArticle]:
        """Pull >= 30 articles, normalize to clean Markdown, and write `<slug>.md` files."""
        self.settings.output_dir.mkdir(parents=True, exist_ok=True)

        raw_by_id: dict[int, dict[str, Any]] = {}

        # 1. Fetch core OptiBot FAQ articles first so key customer topics are always present
        for core_id in CORE_ARTICLE_IDS:
            article = self.fetch_article_by_id(core_id)
            if article:
                raw_by_id[int(article["id"])] = article

        # 2. Fill up to max_articles with the most recently updated articles (captures daily changes)
        recent_needed = self.settings.max_articles + len(CORE_ARTICLE_IDS)
        for article in self.fetch_recent_articles(limit=recent_needed):
            art_id = int(article["id"])
            if art_id not in raw_by_id:
                raw_by_id[art_id] = article
            if len(raw_by_id) >= self.settings.max_articles:
                break

        used_slugs: dict[str, int] = {}
        scraped_articles: list[ScrapedArticle] = []

        for art_id, raw in raw_by_id.items():
            title = (raw.get("title") or f"Article {art_id}").strip()
            html_url = (raw.get("html_url") or "").strip()
            updated_at = (raw.get("updated_at") or "").strip()
            html_body = raw.get("body") or ""

            body_md = html_to_clean_markdown(html_body)
            if not body_md:
                logger.warning("Article %s (%s) produced empty Markdown, skipping.", art_id, title)
                continue

            base_slug = slugify_article(html_url, title, art_id)
            if base_slug in used_slugs and used_slugs[base_slug] != art_id:
                slug = f"{base_slug}-{art_id}"
            else:
                slug = base_slug
            used_slugs[slug] = art_id

            content_hash = compute_content_hash(body_md, title=title, html_url=html_url)
            full_markdown = format_article_markdown(
                article_id=art_id,
                title=title,
                html_url=html_url,
                updated_at=updated_at,
                body_markdown=body_md,
            )

            file_path = self.settings.output_dir / f"{slug}.md"
            file_path.write_text(full_markdown, encoding="utf-8")

            scraped_articles.append(
                ScrapedArticle(
                    article_id=art_id,
                    title=title,
                    slug=slug,
                    html_url=html_url,
                    updated_at=updated_at,
                    content_hash=content_hash,
                    markdown_content=full_markdown,
                    file_path=file_path,
                )
            )

        logger.info(
            "Scraped and normalized %d articles into '%s'.",
            len(scraped_articles),
            self.settings.output_dir,
        )
        return scraped_articles


def main() -> None:
    """Standalone CLI entry point for Phase 1 scraping & normalization."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    settings = Settings.from_env()
    scraper = ZendeskScraper(settings)
    articles = scraper.scrape_and_save()
    print(f"Successfully scraped {len(articles)} Markdown articles -> {settings.output_dir}")


if __name__ == "__main__":
    main()
