"""Unit tests for stateless delta detection, API_KEY alias config, and daily job execution."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import main as job_main
from src.config import Settings
from src.scraper import ScrapedArticle
from src.vector_store import RemoteDocumentRecord, SyncSummary, compute_delta_plan


def _make_article(article_id: int, slug: str, content_hash: str) -> ScrapedArticle:
    return ScrapedArticle(
        article_id=article_id,
        title=f"Title {article_id}",
        slug=slug,
        html_url=f"https://support.optisigns.com/hc/en-us/articles/{article_id}-{slug}",
        updated_at="2026-12-23T00:00:00Z",
        content_hash=content_hash,
        markdown_content=f"# Title {article_id}\n\nArticle URL: https://support.optisigns.com/hc/en-us/articles/{article_id}-{slug}\n\nBody.",
        file_path=Path(f"data/articles/{slug}.md"),
    )


def test_compute_delta_plan_classifies_added_updated_skipped() -> None:
    a_unchanged = _make_article(1, "unchanged-doc", "hash_same")
    a_modified = _make_article(2, "modified-doc", "hash_new_v2")
    a_brand_new = _make_article(3, "new-doc", "hash_fresh")

    remote_state = {
        "1": RemoteDocumentRecord(
            document_name="fileSearchStores/store1/documents/doc1",
            display_name="unchanged-doc.md",
            article_id="1",
            slug="unchanged-doc",
            content_hash="hash_same",
            article_url=a_unchanged.html_url,
            chunk_count=2,
        ),
        "2": RemoteDocumentRecord(
            document_name="fileSearchStores/store1/documents/doc2",
            display_name="modified-doc.md",
            article_id="2",
            slug="modified-doc",
            content_hash="hash_old_v1",
            article_url=a_modified.html_url,
            chunk_count=3,
        ),
    }

    to_add, to_update, to_skip = compute_delta_plan(
        [a_unchanged, a_modified, a_brand_new],
        remote_state,
    )

    assert [a.article_id for a in to_add] == [3]
    assert [(a.article_id, old.content_hash) for a, old in to_update] == [(2, "hash_old_v1")]
    assert [a.article_id for a in to_skip] == [1]


def test_settings_accepts_docker_api_key_alias_and_enforces_min_30_articles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("API_KEY", "docker_test_key_123")
    monkeypatch.setenv("MAX_ARTICLES", "15")

    cfg = Settings.from_env()
    assert cfg.gemini_api_key == "docker_test_key_123"
    assert cfg.max_articles == 30


def test_run_job_writes_last_run_artefact_and_returns_counts(tmp_path: Path) -> None:
    cfg = Settings(
        zendesk_base_url="https://support.optisigns.com",
        max_articles=30,
        output_dir=tmp_path / "articles",
        manifest_path=tmp_path / "manifest.json",
        gemini_api_key="fake_key_for_unit_test",
        gemini_model="gemini-3.5-flash",
        vector_store_display_name="optibot-test-store",
    )

    sample_articles = [_make_article(i, f"doc-{i}", f"hash-{i}") for i in range(1, 31)]
    fake_summary = SyncSummary(
        store_name="fileSearchStores/teststore-123",
        store_display_name="optibot-test-store",
        total_scraped=30,
        added=2,
        updated=1,
        skipped=27,
        files_embedded=3,
        chunks_embedded=7,
        total_remote_files=30,
        total_remote_chunks=65,
        timestamp_utc="2026-12-23T04:30:00+00:00",
    )

    with (
        patch.object(job_main, "ZendeskScraper") as mock_scraper_cls,
        patch.object(job_main, "GeminiVectorStoreSync") as mock_sync_cls,
    ):
        mock_scraper = MagicMock()
        mock_scraper.scrape_and_save.return_value = sample_articles
        mock_scraper_cls.return_value = mock_scraper

        mock_sync = MagicMock()
        mock_sync.sync_articles.return_value = fake_summary
        mock_sync_cls.return_value = mock_sync

        result = job_main.run_job(cfg)

    assert result.added == 2
    assert result.updated == 1
    assert result.skipped == 27

    artefact_file = tmp_path / "last_run.json"
    assert artefact_file.exists()
    artefact = json.loads(artefact_file.read_text(encoding="utf-8"))
    assert artefact["status"] == "success"
    assert artefact["counts"]["added"] == 2
    assert artefact["counts"]["updated"] == 1
    assert artefact["counts"]["skipped"] == 27
    assert artefact["counts"]["files_embedded"] == 3
    assert artefact["counts"]["chunks_embedded"] == 7
