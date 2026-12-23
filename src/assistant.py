"""OptiBot AI Assistant configuration and FileSearch verification helper."""

from __future__ import annotations

import logging
import re
import sys

from google import genai
from google.genai import types

from src.config import Settings
from src.vector_store import GeminiVectorStoreSync

logger = logging.getLogger(__name__)

# Verbatim system prompt mandated by the take-home specification (Section 2)
OPTIBOT_SYSTEM_PROMPT = """You are OptiBot, the customer-support bot for OptiSigns.com.
• Tone: helpful, factual, concise.
• Only answer using the uploaded docs.
• Max 5 bullet points; else link to the doc.
• Cite up to 3 "Article URL:" lines per reply."""

# Ordered fallback models when a specific Gemini cluster experiences temporary 503 high demand
FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
)


def ask_optibot(
    question: str,
    settings: Settings | None = None,
    store_name: str | None = None,
) -> str:
    """Query Gemini assistant grounded exclusively on the uploaded FileSearchStore."""
    cfg = settings or Settings.from_env()
    resolved_store_name = store_name
    if not resolved_store_name:
        syncer = GeminiVectorStoreSync(cfg)
        store = syncer.get_or_create_store()
        resolved_store_name = store.name or ""

    # Short per-attempt retry so transient 503s fail over immediately to available Flash models
    client = genai.Client(
        api_key=cfg.gemini_api_key,
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=2)
        ),
    )

    candidate_models: list[str] = []
    for model_name in (cfg.gemini_model, *FALLBACK_MODELS):
        if model_name and model_name not in candidate_models:
            candidate_models.append(model_name)

    last_exc: Exception | None = None
    for model_name in candidate_models:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=question,
                config=types.GenerateContentConfig(
                    system_instruction=OPTIBOT_SYSTEM_PROMPT,
                    temperature=0.1,
                    tools=[
                        types.Tool(
                            file_search=types.FileSearch(
                                file_search_store_names=[resolved_store_name],
                                top_k=5,
                            )
                        )
                    ],
                ),
            )
            text = (response.text or "").strip()
            return _ensure_article_url_lines(text)
        except Exception as exc:
            last_exc = exc
            err_text = str(exc)
            if any(code in err_text for code in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "404")):
                logger.warning(
                    "Model '%s' unavailable (%s); failing over to next Gemini model...",
                    model_name,
                    err_text[:100],
                )
                continue
            raise

    assert last_exc is not None
    raise last_exc


def _ensure_article_url_lines(answer: str) -> str:
    """Ensure article URLs cited by lighter fallback models use the canonical 'Article URL:' line format."""
    if not answer or "Article URL:" in answer:
        return answer

    urls = re.findall(
        r"https://support\.optisigns\.com/hc/en-us/articles/[^\s)\]>\"']+",
        answer,
    )
    unique_urls: list[str] = []
    for u in urls:
        cleaned = u.rstrip(".,;")
        if cleaned not in unique_urls:
            unique_urls.append(cleaned)
        if len(unique_urls) >= 3:
            break

    if not unique_urls:
        return answer

    # Strip trailing conversational "For more details, see..." line if it duplicates the citation URL
    trimmed = re.sub(
        r"\n+(?:For more (?:details|information)|See|Read more)[^\n]*https://support\.optisigns\.com/hc/en-us/articles/[^\n]*$",
        "",
        answer,
        flags=re.IGNORECASE,
    ).strip()
    citation_block = "\n".join(f"Article URL: {u}" for u in unique_urls)
    return f"{trimmed}\n\n{citation_block}"


def main() -> None:
    """Run sanity-check query against the live Gemini FileSearchStore."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    question = (
        " ".join(sys.argv[1:]).strip()
        if len(sys.argv) > 1
        else "How do I add a YouTube video?"
    )
    print(f"Question: {question}\n" + "-" * 60)
    answer = ask_optibot(question)
    print(answer)


if __name__ == "__main__":
    main()
