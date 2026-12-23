# Kestrel Doc Sync — Knowledge-Base Scraper & RAG Indexer

Automated pipeline that ingests **40+ Help Center articles** (`support.optisigns.com` via Zendesk API), normalizes messy HTML into clean Markdown (`<slug>.md`), and synchronizes deltas into a managed **Google Gemini `FileSearchStore`** vector database via Python API for grounded customer-support Q&A (**OptiBot**).

## 1. Setup

1. **Prerequisites**: Python 3.11+ (or Docker) and a Google Gemini API Key ([Google AI Studio](https://aistudio.google.com/)).
2. **Configure environment**:
   ```bash
   cp .env.sample .env
   # Set GEMINI_API_KEY=<your_key> (or pass -e API_KEY=<your_key> in Docker)
   pip install -r requirements.txt
   ```

## 2. How to Run Locally & via Docker

```bash
# Run full daily pipeline once (scrape -> normalize -> delta check -> API vector upload -> exit 0)
python main.py

# Launch local OptiBot Web Playground UI connected directly to the Gemini FileSearchStore
python -m src.playground          # Opens http://localhost:8000 (or CLI check: python -m src.assistant)

# Run unit tests (Markdown cleaning, relative links/code blocks, chunking, stateless delta sync)
pytest -v

# Build & run via Docker (supports `docker run -e API_KEY=... <image> main.py`, runs once and exits 0)
docker build -t kestrel-doc-sync .
docker run --rm -e API_KEY="your_gemini_api_key" kestrel-doc-sync main.py
```

## 3. Chunking Strategy & Stateless Delta Sync

- **HTML → Clean Markdown (`src/markdown_cleaner.py`)**: Strips nav, ads, scripts, empty anchors, and promotional footers; preserves ATX headings, relative links (`#anchor`, `/hc/...`), data tables, callout blockquotes, and multi-line fenced code blocks; prepends canonical `Article URL:` metadata.
- **Chunking Strategy (`src/chunker.py` + Gemini `ChunkingConfig`)**: Each document is indexed using a **500-token window with a 50-token (10%) overlap** (`WhiteSpaceConfig`). Before indexing, H2 (`##`) section boundaries outside code fences are enriched with a `Source: <Title> | Article URL: <url>` header so every retrieved chunk retains exact source attribution (**40 files → 87 embedded chunks**).
- **Stateless Delta Detection (`src/vector_store.py`)**: Each uploaded document stores its `article_id`, `content_hash` (SHA-256 of normalized content), and `chunk_count` inside remote `FileSearchStore` `custom_metadata`. Ephemeral daily containers compare scraped hashes against remote store metadata, uploading only `added` or `updated` articles (deleting stale versions first) and skipping unchanged ones (`skipped`).

## 4. Daily Job Deployment & Logs

Scheduled to run **once daily at `00:00 UTC`** (`0 0 * * *`) inside Docker via **Railway Cron** ([`railway.json`](railway.json)) and **GitHub Actions Docker Runner** ([`.github/workflows/daily-sync.yml`](.github/workflows/daily-sync.yml)):

- **Public Live Last-Run Artefact & Stdout Log**: https://tuduc2k4.github.io/kestrel-doc-sync/
- **Daily Scheduled Docker Job Runs & Artefacts**: https://github.com/TuDuc2k4/kestrel-doc-sync/actions/workflows/daily-sync.yml
- **Latest Run Snapshot in Repo**: [`data/last_run.json`](data/last_run.json)

## 5. Assistant Sanity Check (`"How do I add a YouTube video?"`)

> *Note: Because Google AI Studio's web Playground UI does not surface API-created `fileSearchStores` in its visual sidebar (and UI drag-and-drop is disallowed), `src/playground.py` provides a lightweight web UI querying the API-populated `FileSearchStore` directly with the verbatim system prompt.*

![OptiBot answering sample YouTube question with cited Article URL](assets/optibot-screenshot.png)
