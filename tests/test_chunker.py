"""Unit tests for Markdown section context enrichment and token-window chunking."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.chunker import (
    inject_section_context,
    prepare_document_for_indexing,
    split_into_token_chunks,
)
from src.scraper import ScrapedArticle


def test_inject_section_context_enriches_h2_but_ignores_fenced_code_blocks() -> None:
    md = (
        "# Sample Guide\n\n"
        "Article URL: https://support.optisigns.com/hc/en-us/articles/999-Sample\n\n"
        "## Setup Steps\n\n"
        "```bash\n"
        "## This comment inside a code block must NOT get a Source line!\n"
        "echo hello\n"
        "```\n\n"
        "## Troubleshooting\n\n"
        "Check network connectivity.\n"
    )
    enriched = inject_section_context(
        md,
        title="Sample Guide",
        html_url="https://support.optisigns.com/hc/en-us/articles/999-Sample",
    )

    assert "## Setup Steps\nSource: Sample Guide | Article URL: https://support.optisigns.com/hc/en-us/articles/999-Sample" in enriched
    assert "## Troubleshooting\nSource: Sample Guide | Article URL: https://support.optisigns.com/hc/en-us/articles/999-Sample" in enriched
    # Inside fenced bash block, the next line must remain `echo hello`
    assert "## This comment inside a code block must NOT get a Source line!\necho hello" in enriched


def test_split_into_token_chunks_overlap_and_validation() -> None:
    long_text = " ".join(f"word{i}" for i in range(900))
    chunks = split_into_token_chunks(long_text, max_tokens=200, overlap_tokens=40)

    assert len(chunks) >= 6
    # Verify consecutive chunks overlap cleanly
    first_words = chunks[0].split()
    second_words = chunks[1].split()
    assert first_words[-10:] == second_words[20:30]

    with pytest.raises(ValueError):
        split_into_token_chunks("hello world", max_tokens=0, overlap_tokens=0)

    with pytest.raises(ValueError):
        split_into_token_chunks("hello world", max_tokens=100, overlap_tokens=100)


def test_prepare_document_for_indexing_counts_chunks() -> None:
    body = "## Section One\n\n" + ("OptiSigns digital signage instructions. " * 220)
    article = ScrapedArticle(
        article_id=101,
        title="Test Article",
        slug="test-article",
        html_url="https://support.optisigns.com/hc/en-us/articles/101-Test",
        updated_at="2026-12-01T00:00:00Z",
        content_hash="abc123hash",
        markdown_content=body,
        file_path=Path("data/articles/test-article.md"),
    )
    prepared = prepare_document_for_indexing(article, max_tokens=300, overlap_tokens=30)
    assert prepared.chunk_count >= 3
    assert "Article URL: https://support.optisigns.com/hc/en-us/articles/101-Test" in prepared.enriched_markdown
