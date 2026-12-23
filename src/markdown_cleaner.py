"""HTML-to-Markdown normalization for Zendesk Help Center articles."""

from __future__ import annotations

import hashlib
import re
from urllib.parse import urlparse

from bs4 import BeautifulSoup, Comment, NavigableString, Tag
from markdownify import MarkdownConverter


# CSS selectors for navigation, ads, widgets, and non-article chrome
NOISE_SELECTORS: tuple[str, ...] = (
    "nav",
    "header",
    "footer",
    "aside",
    "script",
    "style",
    "noscript",
    "form",
    "button",
    "svg",
    ".breadcrumbs",
    ".sub-nav",
    ".article-sidebar",
    ".article-relatives",
    ".article-votes",
    ".article-footer",
    ".article-share",
    ".share",
    ".ad",
    ".ads",
    ".advertisement",
    ".cookie-banner",
    "[role='navigation']",
    "[aria-label='breadcrumbs']",
)

# Trailing promotional/SEO boilerplate commonly appended to OptiSigns articles
PROMO_BOILERPLATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:^|\n)#{1,6}\s*That[’']s all!?\s*\n+"
        r"(?:OptiSigns is the leader in \[?digital signage software\]?.*|"
        r"If you have any additional questions,?\s*concerns.*)?$",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"\n*OptiSigns is the leader in \[?digital signage software\]?"
        r"(?:\([^)]*\))?\.?\s*If you have any additional questions.*$",
        re.IGNORECASE | re.DOTALL,
    ),
)


class CleanMarkdownConverter(MarkdownConverter):
    """Custom Markdownify converter preserving code blocks, headings, and relative links."""

    def convert_pre(self, el: Tag, text: str, parent_tags: set[str]) -> str:
        code_el = el.find("code")
        lang = _detect_code_language(code_el or el)
        raw_code = el.get_text()
        # Trim only leading/trailing blank lines while keeping indentation intact
        cleaned_code = raw_code.strip("\r\n")
        if not cleaned_code.strip():
            return ""
        fence = "```"
        if "`" * 3 in cleaned_code:
            fence = "````"
        return f"\n\n{fence}{lang}\n{cleaned_code}\n{fence}\n\n"

    def convert_a(self, el: Tag, text: str, parent_tags: set[str]) -> str:
        href = (el.get("href") or "").strip()
        label = re.sub(r"\s+", " ", text).strip()
        if not href:
            return label
        # Skip empty links with no visible text (e.g. stray anchor tags)
        if not label:
            img = el.find("img")
            if img:
                return super().convert_a(el, text, parent_tags)
            return ""
        # Preserve relative links (#anchor, /hc/..., ./..., ../...) and full URLs verbatim
        return f"[{label}]({href})"


def _detect_code_language(tag: Tag) -> str:
    """Extract language identifier from data-language or class='language-xxx'."""
    data_lang = (tag.get("data-language") or "").strip().lower()
    if data_lang:
        return re.sub(r"[^a-z0-9_+-]", "", data_lang)

    classes = tag.get("class") or []
    if isinstance(classes, str):
        classes = classes.split()
    for cls in classes:
        match = re.match(r"^(?:language|lang)-([a-zA-Z0-9_+-]+)$", cls.strip())
        if match:
            return match.group(1).lower()
    return ""


def _preprocess_dom(soup: BeautifulSoup) -> Tag:
    """Strip noise elements, fix <pre><br> code blocks, and clean inline spans."""
    # If full HTML page was passed, isolate main article body first when available
    article_root = (
        soup.select_one(".article-body")
        or soup.select_one("article")
        or soup.body
        or soup
    )

    # Remove HTML comments
    for comment in article_root.find_all(string=lambda t: isinstance(t, Comment)):
        comment.extract()

    # Remove nav, ads, scripts, styles, sidebars, widgets
    for selector in NOISE_SELECTORS:
        for node in article_root.select(selector):
            node.decompose()

    # Convert embedded video iframes (e.g., YouTube tutorials) into clean links; remove ad/tracker iframes
    for iframe in list(article_root.find_all("iframe")):
        src = (iframe.get("src") or "").strip()
        if src and any(host in src for host in ("youtube.com", "youtu.be", "vimeo.com", "loom.com")):
            normalized_src = f"https:{src}" if src.startswith("//") else src
            replacement = soup.new_tag("p")
            link = soup.new_tag("a", href=normalized_src)
            link.string = f"Embedded Video ({normalized_src})"
            replacement.append(link)
            iframe.replace_with(replacement)
        else:
            iframe.decompose()

    # Fix <pre> blocks: replace <br> with literal newlines and unwrap syntax-highlight <span> tags
    for pre in article_root.find_all("pre"):
        for br in pre.find_all("br"):
            br.replace_with(NavigableString("\n"))
        for span in pre.find_all("span"):
            span.unwrap()

    # Remove empty bookmark anchors (<a name="Section"></a> or <a id="Section"></a>)
    for anchor in list(article_root.find_all("a")):
        href = (anchor.get("href") or "").strip()
        has_img = anchor.find("img") is not None
        if not href and not anchor.get_text(strip=True) and not has_img:
            anchor.decompose()

    # Unwrap decorative <span> tags (inline color/font-family spans from Zendesk WYSIWYG)
    for span in list(article_root.find_all("span")):
        span.unwrap()

    # Convert 1-column callout tables (Zendesk TIP/NOTE/WARNING boxes) into <blockquote>
    for table in list(article_root.find_all("table")):
        rows = table.find_all("tr")
        if rows and all(len(row.find_all(["td", "th"], recursive=False)) <= 1 for row in rows):
            bq = soup.new_tag("blockquote")
            for row in rows:
                cell = row.find(["td", "th"], recursive=False)
                if cell and cell.get_text(strip=True):
                    p = soup.new_tag("p")
                    for child in list(cell.contents):
                        p.append(child.extract())
                    bq.append(p)
            if bq.contents:
                table.replace_with(bq)
            else:
                table.decompose()

    # Normalize leading/trailing spaces inside inline emphasis tags so `<strong>Save </strong>to`
    # converts cleanly to `**Save** to` rather than `**Save**to`
    for inline_tag in list(article_root.find_all(["strong", "b", "em", "i"])):
        if inline_tag.string is not None:
            raw_txt = str(inline_tag.string)
            stripped_txt = raw_txt.strip()
            if not stripped_txt:
                inline_tag.replace_with(NavigableString(raw_txt))
                continue
            leading = " " if raw_txt[:1].isspace() else ""
            trailing = " " if raw_txt[-1:].isspace() else ""
            if leading or trailing:
                inline_tag.string.replace_with(stripped_txt)
                if leading:
                    inline_tag.insert_before(NavigableString(" "))
                if trailing:
                    inline_tag.insert_after(NavigableString(" "))

    return article_root


def _postprocess_markdown(markdown_text: str) -> str:
    """Normalize whitespace, headings, and remove trailing marketing boilerplate."""
    text = markdown_text.replace("\r\n", "\n").replace("\r", "\n")
    # Replace non-breaking spaces and zero-width spaces
    text = text.replace("\u00a0", " ").replace("\u200b", "")

    # Clean empty inline formatting artifacts left by WYSIWYG HTML
    text = re.sub(r"(?<!\*)\*\*\s*\*\*(?!\*)", "", text)
    text = re.sub(r"__\s*__", "", text)

    # Trim trailing spaces on each line and remove empty headings (e.g., "###   ")
    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        stripped_right = line.rstrip()
        if re.match(r"^#{1,6}\s*$", stripped_right):
            continue
        cleaned_lines.append(stripped_right)
    text = "\n".join(cleaned_lines)

    # Remove trailing OptiSigns SEO/promo footer if present
    for pattern in PROMO_BOILERPLATE_PATTERNS:
        text = pattern.sub("", text)

    # Collapse 3+ consecutive newlines into 2 newlines
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def html_to_clean_markdown(html_content: str) -> str:
    """Convert raw Zendesk article HTML into clean, normalized Markdown."""
    if not html_content or not html_content.strip():
        return ""

    soup = BeautifulSoup(html_content, "lxml")
    clean_root = _preprocess_dom(soup)

    converter = CleanMarkdownConverter(
        heading_style="ATX",
        bullets="-",
        strong_em_symbol="*",
        escape_asterisks=False,
        escape_underscores=False,
    )
    raw_md = converter.convert_soup(clean_root)
    return _postprocess_markdown(raw_md)


def slugify_article(html_url: str, title: str, article_id: int | str) -> str:
    """Generate a clean, deterministic `<slug>` filename stem for an article."""
    slug_candidate = ""
    if html_url:
        path = urlparse(html_url).path.rstrip("/")
        last_segment = path.split("/")[-1] if path else ""
        # Zendesk URLs look like: /hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns
        slug_candidate = re.sub(r"^\d+-", "", last_segment)

    if not slug_candidate or slug_candidate.isdigit():
        slug_candidate = title

    slug = slug_candidate.lower().strip()
    slug = re.sub(r"[^a-z0-9]+", "-", slug).strip("-")
    if not slug:
        slug = f"article-{article_id}"
    return slug[:100].rstrip("-")


def format_article_markdown(
    *,
    article_id: int | str,
    title: str,
    html_url: str,
    updated_at: str,
    body_markdown: str,
) -> str:
    """Wrap normalized article Markdown with canonical header metadata for accurate RAG citation."""
    clean_title = re.sub(r"\s+", " ", title).strip()
    header_lines = [
        f"# {clean_title}",
        "",
        f"Article URL: {html_url}",
        f"Article ID: {article_id}",
    ]
    if updated_at:
        header_lines.append(f"Last Updated: {updated_at}")
    header_lines.extend(["", "---", ""])
    return "\n".join(header_lines) + body_markdown.strip() + "\n"


def compute_content_hash(markdown_body: str, title: str = "", html_url: str = "") -> str:
    """Compute a stable SHA-256 digest of the article's normalized content (ignoring timestamps)."""
    canonical = f"{title.strip()}\n{html_url.strip()}\n{markdown_body.strip()}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
