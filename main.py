"""Daily scraper-uploader job entry point (`python main.py`).

Workflow:
1. Re-scrape >= 30 support articles from support.optisigns.com via Zendesk API and normalize to Markdown.
2. Detect new and updated articles against the remote Gemini FileSearchStore (`content_hash` metadata).
3. Upload only the delta (add new files, replace modified files, skip unchanged files).
4. Log counts (`added`, `updated`, `skipped`, plus `files_embedded` and `chunks_embedded`), write a
   last-run artefact report, and exit 0.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.config import Settings
from src.scraper import ZendeskScraper
from src.vector_store import GeminiVectorStoreSync, SyncSummary

logger = logging.getLogger("optibot.job")


def configure_logging(log_file: Path | None = None) -> None:
    """Configure clean stdout logging (and optional file log artefact)."""
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, mode="w", encoding="utf-8"))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )
    for noisy in ("httpx", "httpx2", "httpcore", "urllib3", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def run_job(settings: Settings | None = None) -> SyncSummary:
    """Execute one complete scrape -> delta check -> vector store upload cycle."""
    cfg = settings or Settings.from_env()
    if not cfg.gemini_api_key:
        raise ValueError(
            "Missing API key. Provide GEMINI_API_KEY or API_KEY (e.g. `docker run -e API_KEY=...`)."
        )

    started_at = datetime.now(timezone.utc)
    logger.info("Starting daily knowledge-base sync job at %s", started_at.isoformat())

    scraper = ZendeskScraper(cfg)
    articles = scraper.scrape_and_save()
    if len(articles) < 30:
        logger.warning(
            "Scraped %d articles (target is >= 30). Check Zendesk API connectivity.",
            len(articles),
        )

    uploader = GeminiVectorStoreSync(cfg)
    summary = uploader.sync_articles(articles)

    # Persist last-run artefact JSON next to manifest
    artefact_path = cfg.manifest_path.parent / "last_run.json"
    artefact_path.parent.mkdir(parents=True, exist_ok=True)
    artefact_payload = {
        "status": "success",
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": summary.timestamp_utc,
        "counts": {
            "scraped": summary.total_scraped,
            "added": summary.added,
            "updated": summary.updated,
            "skipped": summary.skipped,
            "files_embedded": summary.files_embedded,
            "chunks_embedded": summary.chunks_embedded,
            "total_remote_files": summary.total_remote_files,
            "total_remote_chunks": summary.total_remote_chunks,
        },
        "vector_store": {
            "name": summary.store_name,
            "display_name": summary.store_display_name,
        },
    }
    artefact_path.write_text(
        json.dumps(artefact_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    logger.info(
        "Job finished successfully | added=%d | updated=%d | skipped=%d | "
        "embedded=%d files (%d chunks) | store_total=%d files (%d chunks)",
        summary.added,
        summary.updated,
        summary.skipped,
        summary.files_embedded,
        summary.chunks_embedded,
        summary.total_remote_files,
        summary.total_remote_chunks,
    )
    return summary


def main() -> int:
    """CLI entry point returning exit code 0 on success."""
    settings = Settings.from_env()
    log_path = settings.manifest_path.parent / "last_run.log"
    configure_logging(log_file=log_path)

    try:
        summary = run_job(settings)
        print(
            f"SUMMARY: added={summary.added} updated={summary.updated} skipped={summary.skipped} "
            f"files_embedded={summary.files_embedded} chunks_embedded={summary.chunks_embedded}"
        )
        return 0
    except Exception as exc:
        logger.exception("Daily sync job failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
