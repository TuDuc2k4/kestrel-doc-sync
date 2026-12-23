"""OptiBot AI Assistant configuration and FileSearch verification helper."""

from __future__ import annotations

import sys

from google import genai
from google.genai import types

from src.config import Settings
from src.vector_store import GeminiVectorStoreSync

# Verbatim system prompt mandated by the take-home specification (Section 2)
OPTIBOT_SYSTEM_PROMPT = """You are OptiBot, the customer-support bot for OptiSigns.com.
• Tone: helpful, factual, concise.
• Only answer using the uploaded docs.
• Max 5 bullet points; else link to the doc.
• Cite up to 3 "Article URL:" lines per reply."""


def ask_optibot(question: str, settings: Settings | None = None) -> str:
    """Query Gemini assistant grounded exclusively on the uploaded FileSearchStore."""
    cfg = settings or Settings.from_env()
    syncer = GeminiVectorStoreSync(cfg)
    store = syncer.get_or_create_store()

    client = genai.Client(api_key=cfg.gemini_api_key)
    response = client.models.generate_content(
        model=cfg.gemini_model,
        contents=question,
        config=types.GenerateContentConfig(
            system_instruction=OPTIBOT_SYSTEM_PROMPT,
            temperature=0.1,
            tools=[
                types.Tool(
                    file_search=types.FileSearch(
                        file_search_store_names=[store.name or ""],
                        top_k=5,
                    )
                )
            ],
        ),
    )
    return (response.text or "").strip()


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
