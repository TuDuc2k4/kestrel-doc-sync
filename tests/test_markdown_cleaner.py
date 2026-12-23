"""Unit tests for HTML-to-Markdown normalization and metadata formatting."""

from __future__ import annotations

from src.markdown_cleaner import (
    compute_content_hash,
    format_article_markdown,
    html_to_clean_markdown,
    slugify_article,
)


def test_removes_nav_ads_scripts_and_promo_footer() -> None:
    raw_html = """
    <html>
      <body>
        <nav><a href="/home">Home Navigation</a></nav>
        <div class="breadcrumbs">Support > Apps</div>
        <div class="advertisement">Buy Enterprise Now!</div>
        <article class="article-body">
          <h2>Getting Started</h2>
          <p>Pair your screen with OptiSigns.</p>
          <script>window.trackAds();</script>
          <h3><span>That’s all!</span></h3>
          <p>OptiSigns is the leader in <a href="https://www.optisigns.com/">digital signage software</a>.
          If you have any additional questions, concerns or any feedback about OptiSigns, feel free to reach out.</p>
        </article>
        <footer>Copyright Footer</footer>
      </body>
    </html>
    """
    md = html_to_clean_markdown(raw_html)

    assert "## Getting Started" in md
    assert "Pair your screen with OptiSigns." in md
    assert "Home Navigation" not in md
    assert "Buy Enterprise Now" not in md
    assert "trackAds" not in md
    assert "Copyright Footer" not in md
    assert "OptiSigns is the leader in" not in md
    assert "That’s all!" not in md


def test_preserves_relative_links_and_strips_empty_bookmark_anchors() -> None:
    raw_html = """
    <div>
      <p><a name="WhatYoullNeed"></a></p>
      <h2>What You'll Need</h2>
      <ul>
        <li><a href="#Troubleshooting">Jump to Troubleshooting</a></li>
        <li><a href="/hc/en-us/articles/360051014713-YouTube">Relative Article Link</a></li>
        <li><a href="../sections/123-apps">Parent Relative Link</a></li>
      </ul>
    </div>
    """
    md = html_to_clean_markdown(raw_html)

    assert "[Jump to Troubleshooting](#Troubleshooting)" in md
    assert "[Relative Article Link](/hc/en-us/articles/360051014713-YouTube)" in md
    assert "[Parent Relative Link](../sections/123-apps)" in md
    assert "[]()" not in md


def test_preserves_fenced_code_blocks_with_br_and_prism_spans() -> None:
    raw_html = """
    <div>
      <p>Run this GraphQL mutation:</p>
      <pre><code class="language-json" data-language="json">mutation <span class="token punctuation">{</span><br>  pairDevice(code: <span class="token string">"ABC123"</span>)<br><span class="token punctuation">}</span></code></pre>
    </div>
    """
    md = html_to_clean_markdown(raw_html)

    expected_block = '```json\nmutation {\n  pairDevice(code: "ABC123")\n}\n```'
    assert expected_block in md


def test_converts_single_column_callout_table_to_blockquote_and_keeps_data_table() -> None:
    raw_html = """
    <div>
      <table>
        <tr><td><strong>TIP</strong></td></tr>
        <tr><td>Use Start At under Playback Options.</td></tr>
      </table>
      <table>
        <tr><th>Plan</th><th>Screens</th></tr>
        <tr><td>Standard</td><td>Unlimited</td></tr>
      </table>
    </div>
    """
    md = html_to_clean_markdown(raw_html)

    assert "> **TIP**" in md
    assert "> Use Start At under Playback Options." in md
    assert "| Plan | Screens |" in md
    assert "| Standard | Unlimited |" in md


def test_slugify_and_format_article_markdown_and_hash() -> None:
    url = "https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns"
    slug = slugify_article(url, "How to Use YouTube with OptiSigns", 360051014713)
    assert slug == "how-to-use-youtube-with-optisigns"

    formatted = format_article_markdown(
        article_id=360051014713,
        title="How to Use YouTube with OptiSigns",
        html_url=url,
        updated_at="2026-11-25T18:07:32Z",
        body_markdown="## Steps\n\nPaste your link.",
    )
    assert formatted.startswith("# How to Use YouTube with OptiSigns\n")
    assert f"Article URL: {url}" in formatted
    assert "## Steps" in formatted

    # Content hash ignores updated_at timestamp noise when body/title/url are identical
    h1 = compute_content_hash("## Steps\n\nPaste your link.", title="Title", html_url=url)
    h2 = compute_content_hash("  ## Steps\n\nPaste your link.  ", title="Title", html_url=url)
    h3 = compute_content_hash("## Steps\n\nChanged text.", title="Title", html_url=url)
    assert h1 == h2
    assert h1 != h3
