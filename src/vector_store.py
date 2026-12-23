"""Programmatic Gemini File Search Store (Vector Store) uploader with stateless delta sync."""

from __future__ import annotations

import io
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from src.chunker import (
    MAX_OVERLAP_TOKENS,
    MAX_TOKENS_PER_CHUNK,
    PreparedDocument,
    prepare_document_for_indexing,
)
from src.config import Settings
from src.scraper import ScrapedArticle, ZendeskScraper

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RemoteDocumentRecord:
    """Metadata of an article currently indexed in the remote Gemini FileSearchStore."""

    document_name: str
    display_name: str
    article_id: str
    slug: str
    content_hash: str
    article_url: str
    chunk_count: int


@dataclass
class SyncSummary:
    """Execution metrics for a Vector Store delta synchronization run."""

    store_name: str
    store_display_name: str
    total_scraped: int
    added: int
    updated: int
    skipped: int
    files_embedded: int
    chunks_embedded: int
    total_remote_files: int
    total_remote_chunks: int
    timestamp_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_delta_plan(
    articles: list[ScrapedArticle],
    remote_by_article_id: dict[str, RemoteDocumentRecord],
) -> tuple[list[ScrapedArticle], list[ tuple[ScrapedArticle, RemoteDocumentRecord] ], list[ScrapedArticle]]:
    """Classify scraped articles into (to_add, to_update, to_skip) against remote Vector Store state."""
    to_add: list[ScrapedArticle] = []
    to_update: list[tuple[ScrapedArticle, RemoteDocumentRecord]] = []
    to_skip: list[ScrapedArticle] = []

    for article in articles:
        key = str(article.article_id)
        existing = remote_by_article_id.get(key)
        if existing is None:
            to_add.append(article)
        elif existing.content_hash != article.content_hash:
            to_update.append((article, existing))
        else:
            to_skip.append(article)

    return to_add, to_update, to_skip


class GeminiVectorStoreSync:
    """Manages Gemini FileSearchStore creation, stateless delta detection, and document embedding."""

    def __init__(self, settings: Settings, max_workers: int = 4) -> None:
        if not settings.gemini_api_key:
            raise ValueError(
                "Missing Gemini API key. Set GEMINI_API_KEY or API_KEY environment variable."
            )
        self.settings = settings
        self.max_workers = max_workers
        self.client = genai.Client(api_key=settings.gemini_api_key)

    def get_or_create_store(self) -> types.FileSearchStore:
        """Find existing FileSearchStore by display_name or create a new one."""
        target_name = self.settings.vector_store_display_name
        matched_stores: list[types.FileSearchStore] = []
        for store in self.client.file_search_stores.list():
            if store.display_name == target_name:
                matched_stores.append(store)

        if matched_stores:
            # Deterministic selection: pick earliest created store if multiple share display_name
            matched_stores.sort(key=lambda s: str(s.create_time or ""))
            chosen = matched_stores[0]
            logger.info(
                "Using existing Gemini FileSearchStore: %s (%s)",
                chosen.display_name,
                chosen.name,
            )
            return chosen

        created = self.client.file_search_stores.create(
            config=types.CreateFileSearchStoreConfig(display_name=target_name)
        )
        logger.info(
            "Created new Gemini FileSearchStore: %s (%s)",
            created.display_name,
            created.name,
        )
        return created

    def list_remote_documents(self, store_name: str) -> dict[str, RemoteDocumentRecord]:
        """Read indexed documents & custom_metadata directly from Gemini FileSearchStore."""
        records: dict[str, RemoteDocumentRecord] = {}

        for doc in self.client.file_search_stores.documents.list(parent=store_name):
            meta_map: dict[str, Any] = {}
            for item in doc.custom_metadata or []:
                if item.key:
                    if item.string_value is not None:
                        meta_map[item.key] = item.string_value
                    elif item.numeric_value is not None:
                        meta_map[item.key] = item.numeric_value

            article_id = str(meta_map.get("article_id") or "").strip()
            slug = str(meta_map.get("slug") or "").strip()
            content_hash = str(meta_map.get("content_hash") or "").strip()
            article_url = str(meta_map.get("article_url") or "").strip()
            chunk_count = int(meta_map.get("chunk_count") or 1)

            # Skip failed documents so they get cleanly re-uploaded on next run
            state_str = str(doc.state or "")
            if "FAILED" in state_str.upper():
                logger.warning("Deleting failed remote document %s so it can be re-indexed.", doc.name)
                self.delete_remote_document(doc.name)
                continue

            if not article_id:
                # Fallback matching by display_name if a manual document lacks article_id metadata
                continue

            # If duplicate entries for the same article_id exist, remove stale duplicate
            if article_id in records:
                logger.warning("Removing duplicate remote document for article_id=%s", article_id)
                self.delete_remote_document(doc.name)
                continue

            records[article_id] = RemoteDocumentRecord(
                document_name=doc.name or "",
                display_name=doc.display_name or "",
                article_id=article_id,
                slug=slug,
                content_hash=content_hash,
                article_url=article_url,
                chunk_count=chunk_count,
            )

        return records

    def delete_remote_document(self, document_name: str) -> None:
        """Delete a document and all its embedded chunks from the FileSearchStore."""
        if not document_name:
            return
        self.client.file_search_stores.documents.delete(
            name=document_name,
            config=types.DeleteDocumentConfig(force=True),
        )

    def _upload_single_prepared(
        self,
        store_name: str,
        prepared: PreparedDocument,
        poll_timeout_sec: float = 180.0,
        max_attempts: int = 3,
    ) -> int:
        """Upload one enriched Markdown file to FileSearchStore and wait until embedding finishes."""
        article = prepared.article
        payload_bytes = prepared.enriched_markdown.encode("utf-8")

        config = types.UploadToFileSearchStoreConfig(
            display_name=f"{article.slug}.md",
            mime_type="text/markdown",
            chunking_config=types.ChunkingConfig(
                white_space_config=types.WhiteSpaceConfig(
                    max_tokens_per_chunk=MAX_TOKENS_PER_CHUNK,
                    max_overlap_tokens=MAX_OVERLAP_TOKENS,
                )
            ),
            custom_metadata=[
                types.CustomMetadata(key="article_id", string_value=str(article.article_id)),
                types.CustomMetadata(key="slug", string_value=article.slug),
                types.CustomMetadata(key="content_hash", string_value=article.content_hash),
                types.CustomMetadata(key="article_url", string_value=article.html_url),
                types.CustomMetadata(key="updated_at", string_value=article.updated_at),
                types.CustomMetadata(key="chunk_count", numeric_value=float(prepared.chunk_count)),
            ],
        )

        # Dedicated client per worker thread avoids httpx connection pool contention
        worker_client = genai.Client(api_key=self.settings.gemini_api_key)
        last_exc: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            try:
                file_obj = io.BytesIO(payload_bytes)
                operation = worker_client.file_search_stores.upload_to_file_search_store(
                    file_search_store_name=store_name,
                    file=file_obj,
                    config=config,
                )

                deadline = time.monotonic() + poll_timeout_sec
                while not operation.done:
                    if time.monotonic() > deadline:
                        raise TimeoutError(
                            f"Timed out waiting for embedding operation on {article.slug}.md"
                        )
                    time.sleep(1.5)
                    operation = worker_client.operations.get(operation)

                if operation.error:
                    raise RuntimeError(
                        f"Embedding failed for {article.slug}.md: {operation.error}"
                    )

                logger.info(
                    "Embedded '%s.md' (%d chunks, hash=%s)",
                    article.slug,
                    prepared.chunk_count,
                    article.content_hash[:10],
                )
                return prepared.chunk_count
            except Exception as exc:
                last_exc = exc
                if attempt < max_attempts:
                    backoff = 2.0 * attempt
                    logger.warning(
                        "Retry %d/%d uploading '%s.md' after error: %s (sleeping %.1fs)",
                        attempt,
                        max_attempts,
                        article.slug,
                        exc,
                        backoff,
                    )
                    time.sleep(backoff)

        assert last_exc is not None
        raise last_exc

    def sync_articles(self, articles: list[ScrapedArticle]) -> SyncSummary:
        """Synchronize scraped Markdown articles to Gemini FileSearchStore (upload delta only)."""
        store = self.get_or_create_store()
        store_name = store.name or ""

        remote_docs = self.list_remote_documents(store_name)
        to_add, to_update, to_skip = compute_delta_plan(articles, remote_docs)

        logger.info(
            "Delta analysis against remote Vector Store (%d existing docs): "
            "to_add=%d, to_update=%d, to_skip=%d",
            len(remote_docs),
            len(to_add),
            len(to_update),
            len(to_skip),
        )

        # Delete outdated documents before uploading their updated replacements
        for article, old_record in to_update:
            logger.info(
                "Updating article %s (%s): replacing hash %s -> %s",
                article.article_id,
                article.slug,
                old_record.content_hash[:10],
                article.content_hash[:10],
            )
            self.delete_remote_document(old_record.document_name)

        upload_targets: list[PreparedDocument] = [
            prepare_document_for_indexing(article)
            for article in (to_add + [art for art, _ in to_update])
        ]

        files_embedded = 0
        chunks_embedded = 0

        if upload_targets:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                future_to_doc = {
                    pool.submit(self._upload_single_prepared, store_name, prep): prep
                    for prep in upload_targets
                }
                for future in as_completed(future_to_doc):
                    prep = future_to_doc[future]
                    chunk_cnt = future.result()
                    files_embedded += 1
                    chunks_embedded += chunk_cnt

        # Refresh local manifest artefact with current snapshot and run metrics
        skipped_chunks = sum(
            remote_docs[str(a.article_id)].chunk_count for a in to_skip
        )
        total_remote_files = len(remote_docs) - len(to_update) + files_embedded
        total_remote_chunks = skipped_chunks + chunks_embedded

        summary = SyncSummary(
            store_name=store_name,
            store_display_name=store.display_name or self.settings.vector_store_display_name,
            total_scraped=len(articles),
            added=len(to_add),
            updated=len(to_update),
            skipped=len(to_skip),
            files_embedded=files_embedded,
            chunks_embedded=chunks_embedded,
            total_remote_files=total_remote_files,
            total_remote_chunks=total_remote_chunks,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
        )

        self._write_local_manifest(articles, summary)
        logger.info(
            "Sync complete | added=%d, updated=%d, skipped=%d | "
            "embedded this run: %d files (%d chunks) | store total: %d files (%d chunks)",
            summary.added,
            summary.updated,
            summary.skipped,
            summary.files_embedded,
            summary.chunks_embedded,
            summary.total_remote_files,
            summary.total_remote_chunks,
        )
        return summary

    def _write_local_manifest(
        self, articles: list[ScrapedArticle], summary: SyncSummary
    ) -> None:
        """Persist local manifest JSON for inspection and last-run artefact reporting."""
        manifest_path: Path = self.settings.manifest_path
        manifest_path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "last_sync": summary.to_dict(),
            "chunking_strategy": {
                "algorithm": "markdown_section_context_plus_whitespace_token_window",
                "max_tokens_per_chunk": MAX_TOKENS_PER_CHUNK,
                "max_overlap_tokens": MAX_OVERLAP_TOKENS,
            },
            "articles": {
                str(a.article_id): {
                    "title": a.title,
                    "slug": a.slug,
                    "html_url": a.html_url,
                    "updated_at": a.updated_at,
                    "content_hash": a.content_hash,
                }
                for a in sorted(articles, key=lambda x: x.slug)
            },
        }
        manifest_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def main() -> None:
    """CLI entry point to load scraped Markdown files into Gemini FileSearchStore."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    for noisy_logger in ("httpx", "httpx2", "httpcore", "google_genai"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)
    settings = Settings.from_env()
    scraper = ZendeskScraper(settings)
    articles = scraper.scrape_and_save()

    uploader = GeminiVectorStoreSync(settings)
    summary = uploader.sync_articles(articles)
    print(json.dumps(summary.to_dict(), indent=2))


if __name__ == "__main__":
    main()
