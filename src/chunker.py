"""Markdown-aware chunk preparation and token-window chunk estimation for RAG indexing."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from src.scraper import ScrapedArticle

# Gemini FileSearchStore WhiteSpaceConfig parameters (API max is 512 tokens/chunk).
# 500 tokens (~350-380 words) fits complete UI procedures while keeping retrieval focused;
# 50 tokens (10%) overlap preserves context across chunk boundaries.
MAX_TOKENS_PER_CHUNK = 500
MAX_OVERLAP_TOKENS = 50


@dataclass(frozen=True)
class PreparedDocument:
    """Enriched Markdown payload and deterministic chunk breakdown ready for Vector Store upload."""

    article: ScrapedArticle
    enriched_markdown: str
    chunks: list[str]

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)


def estimate_token_count(text: str) -> int:
    """Estimate subword token count for English/Markdown technical text (~1.33 tokens per whitespace word)."""
    words = text.split()
    if not words:
        return 0
    # Combine word-based and character-based estimates so code blocks / URLs are counted accurately
    by_words = math.ceil(len(words) * 1.33)
    by_chars = math.ceil(len(text) / 4.0)
    return max(1, max(by_words, by_chars))


def inject_section_context(markdown_content: str, title: str, html_url: str) -> str:
    """Inject a compact source breadcrumb into H2 sections outside fenced code blocks.

    Why: When a long article (e.g., 3,000+ tokens) is split into 500-token chunks, later chunks
    might not include the top-of-file header. Injecting the source title and Article URL at H2
    boundaries guarantees every retrieved chunk carries the canonical `Article URL:` for citation.
    """
    if not html_url:
        return markdown_content

    lines = markdown_content.splitlines()
    output: list[str] = []
    in_code_fence = False
    fence_marker = ""
    h2_seen = 0

    for line in lines:
        stripped = line.lstrip()
        fence_match = re.match(r"^(`{3,}|~{3,})", stripped)
        if fence_match:
            marker = fence_match.group(1)
            if not in_code_fence:
                in_code_fence = True
                fence_marker = marker[0] * len(marker)
            elif stripped.startswith(fence_marker):
                in_code_fence = False
                fence_marker = ""
            output.append(line)
            continue

        if not in_code_fence and re.match(r"^##\s+\S", line):
            h2_seen += 1
            output.append(line)
            # First H2 right near the top already sits close to the file header; enrich from H2 #1 onward
            output.append(f"Source: {title} | Article URL: {html_url}")
            continue

        output.append(line)

    return "\n".join(output) + "\n"


def split_into_token_chunks(
    text: str,
    max_tokens: int = MAX_TOKENS_PER_CHUNK,
    overlap_tokens: int = MAX_OVERLAP_TOKENS,
) -> list[str]:
    """Simulate token-window chunking with overlap to compute and inspect embedded chunks."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must satisfy 0 <= overlap_tokens < max_tokens")

    words = text.split()
    if not words:
        return []

    # Convert token budget to approximate word window (~1.33 tokens/word => ~0.75 words/token)
    max_words = max(10, int(max_tokens * 0.75))
    overlap_words = max(0, min(max_words - 1, int(overlap_tokens * 0.75)))
    step = max(1, max_words - overlap_words)

    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + max_words)
        chunk_text = " ".join(words[start:end]).strip()
        if chunk_text:
            chunks.append(chunk_text)
        if end >= len(words):
            break
        start += step

    return chunks


def prepare_document_for_indexing(
    article: ScrapedArticle,
    max_tokens: int = MAX_TOKENS_PER_CHUNK,
    overlap_tokens: int = MAX_OVERLAP_TOKENS,
) -> PreparedDocument:
    """Enrich an article's Markdown and calculate its chunk breakdown."""
    enriched = inject_section_context(
        article.markdown_content,
        title=article.title,
        html_url=article.html_url,
    )
    chunks = split_into_token_chunks(
        enriched,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
    )
    return PreparedDocument(
        article=article,
        enriched_markdown=enriched,
        chunks=chunks,
    )
