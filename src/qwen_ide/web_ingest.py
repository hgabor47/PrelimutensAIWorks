from __future__ import annotations

import hashlib
import html as html_lib
import ipaddress
import re
import socket
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urljoin, urlparse

import httpx

WEB_CACHE_DIR = "_web_cache"
MAX_DOWNLOAD_BYTES = 5_000_000  # 5 MB safety limit
USER_AGENT = "PrelimutensAIWorks/0.1 (+https://github.com/prelimutens/PrelimutensAIWorks; local-rag-fetcher)"

# Matches http:// or https:// URLs, including Wikipedia-style parentheses like Mercenary_(video_game)
_URL_CANDIDATE_RE = re.compile(r"https?://[^\s<>\"'{}|\\^`]+", re.IGNORECASE)
# Matches bare domains without scheme (e.g. index.hu, telex.hu/belfold, github.com/foo/bar)
# Restricted to common public web TLDs so code filenames (index.html, core.mjs, app.py) are NEVER matched!
_BARE_DOMAIN_RE = re.compile(
    r"(?<![A-Za-z0-9_@/.\\-])"
    r"((?:[a-zA-Z0-9-]+\.)+(?:hu|com|org|net|eu|gov|edu|io|ai|dev|news|info|uk|de|fr|at|sk|ro|pl|cz|co|tv|gg|me|app|cloud|tech))"
    r"(?:/[^\s<>\"'{}|\\^`]*)?",
    re.IGNORECASE,
)
_TRAILING_PUNCT = ".,;:!?\"'<>[]{}"
_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_ANCHOR_RE = re.compile(r'<a\b[^>]*\bhref\s*=\s*["\']([^"\']+)["\'][^>]*>(.*?)</a>', re.IGNORECASE | re.DOTALL)
_MD_LINK_LINE_RE = re.compile(r"^\s*-\s+\[([^\]]+)\]\((https?://[^)\s]+)\)\s*$")


@dataclass
class WebPageResult:
    url: str
    final_url: str
    title: str
    markdown: str
    chars: int
    rendered_by_browser: bool = False


@dataclass
class WebIngestResult:
    url: str
    rel_path: str
    title: str
    chars: int
    cached: bool
    indexed_chunks: int = 0
    markdown: str = ""
    rendered_by_browser: bool = False


def _strip_trailing_punctuation(raw: str) -> str:
    """
    Strip sentence-ending punctuation from a URL while preserving balanced parentheses
    (e.g., https://en.wikipedia.org/wiki/Mercenary_(video_game)).
    """
    u = raw.strip()
    while u:
        last = u[-1]
        if last in _TRAILING_PUNCT:
            u = u[:-1]
            continue
        if last == ")":
            # Keep ')' only if there are at least as many '(' as ')'
            if u.count(")") > u.count("("):
                u = u[:-1]
                continue
        break
    return u


def extract_urls(text: str, max_urls: int = 3) -> list[str]:
    """
    Extract unique public HTTP(S) URLs from user text in order of appearance.
    Also detects bare web domains without scheme (e.g. `index.hu`, `telex.hu/belfold`)
    while strictly ignoring code filenames (`index.html`, `core.mjs`, `app.py`) and emails.
    """
    if not text:
        return []
    found: list[str] = []
    seen: set[str] = set()

    # 1. Explicit http:// or https:// URLs
    for match in _URL_CANDIDATE_RE.finditer(text):
        cleaned = _strip_trailing_punctuation(match.group(0))
        if not cleaned or cleaned in seen:
            continue
        parsed = urlparse(cleaned)
        if parsed.scheme.lower() in ("http", "https") and parsed.netloc:
            seen.add(cleaned)
            found.append(cleaned)
            if len(found) >= max_urls:
                return found

    # 2. Bare domains (e.g. "index.hu", "en.wikipedia.org/wiki/Asteroids")
    for match in _BARE_DOMAIN_RE.finditer(text):
        raw = _strip_trailing_punctuation(match.group(0))
        if not raw:
            continue
        # Skip if this bare domain is already part of an explicit URL found above
        if any(raw.lower() in u.lower() for u in found):
            continue
        candidate = f"https://{raw}"
        if candidate not in seen:
            seen.add(candidate)
            found.append(candidate)
            if len(found) >= max_urls:
                break
    return found


def validate_public_url(url: str) -> str:
    """
    Validate URL scheme and block localhost / private / link-local IPs (SSRF protection).
    Returns normalized URL or raises ValueError.
    """
    u = url.strip()
    parsed = urlparse(u)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError(f"Only http:// and https:// URLs are allowed (got: {parsed.scheme!r}).")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("URL is missing a hostname.")
    if host in ("localhost", "localhost.localdomain") or host.endswith(".local") or host.endswith(".internal"):
        raise ValueError(f"Blocked local/internal hostname: {host}")

    # Direct IP literal check
    try:
        ip_obj = ipaddress.ip_address(host)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
        ):
            raise ValueError(f"Blocked non-public IP address: {host}")
        return u
    except ValueError as exc:
        if "Blocked non-public" in str(exc):
            raise

    # DNS resolution check
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(f"Could not resolve hostname '{host}': {exc}") from exc

    for info in infos:
        addr = info[4][0]
        try:
            ip_obj = ipaddress.ip_address(addr)
        except ValueError:
            continue
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
        ):
            raise ValueError(f"Blocked non-public resolved IP ({addr}) for host '{host}'.")

    return u


def slugify_url(url: str, date_str: str | None = None) -> str:
    """Create a deterministic, date-stamped, filesystem-safe .md filename for a URL."""
    parsed = urlparse(url)
    host = re.sub(r"[^a-zA-Z0-9]+", "_", parsed.netloc.lower()).strip("_")
    path_raw = unquote(parsed.path or "").strip("/")
    path_slug = re.sub(r"[^a-zA-Z0-9]+", "_", path_raw).strip("_")
    if not path_slug:
        path_slug = "index"
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:8]
    day = date_str or datetime.now().strftime("%Y-%m-%d")
    combined = f"{host}__{path_slug}"[:60].rstrip("_")
    return f"{day}__{combined}_{digest}.md"


def extract_page_links(raw_html: str, base_url: str, max_links: int = 80) -> list[tuple[str, str]]:
    """
    Extract substantive article/content links `(title, absolute_url)` from HTML
    so follow-up questions can automatically click through from front pages to articles.
    """
    if not raw_html or not base_url:
        return []
    links: list[tuple[str, str]] = []
    seen_urls: set[str] = set()
    for m in _ANCHOR_RE.finditer(raw_html):
        href = html_lib.unescape(m.group(1)).strip()
        if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        abs_url = urljoin(base_url, href).split("#", 1)[0].strip()
        parsed = urlparse(abs_url)
        if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
            continue
        if abs_url in seen_urls:
            continue
        raw_label = html_lib.unescape(_TAG_RE.sub(" ", m.group(2)))
        label = re.sub(r"\s+", " ", raw_label).strip().replace("[", "(").replace("]", ")")
        # Skip tiny navigation labels / boilerplate links; keep article titles & meaningful links
        if len(label) < 18 or len(label.split()) < 3:
            continue
        seen_urls.add(abs_url)
        links.append((label[:180], abs_url))
        if len(links) >= max_links:
            break
    return links


_LINK_STOPWORDS = {
    "egy", "van", "nem", "hogy", "volt", "lesz", "mint", "csak", "meg", "már", "még",
    "miért", "miatt", "erről", "arról", "ezzel", "azzal", "szól", "cikk", "oldal", "oldalon",
    "hír", "hírek", "mai", "most", "the", "and", "for", "with", "that", "this", "from",
    "what", "about", "why", "how", "are", "was", "were", "article", "news", "page",
}


def list_recent_cached_links(
    workspace_dir: Path,
    max_links: int = 20,
    max_cache_files: int = 8,
    query: str = "",
) -> list[tuple[str, str]]:
    """
    Return `(title, url)` pairs from `## Extracted Links` of the newest `_web_cache/*.md` files.
    When `query` is provided, ranks all cached links by fuzzy relevance to `query` first so
    articles from an earlier front page (e.g. index.hu) are never crowded out by a newer article's links.
    """
    cache_dir = Path(workspace_dir) / WEB_CACHE_DIR
    if not cache_dir.exists():
        return []
    md_files = sorted(
        (p for p in cache_dir.glob("*.md") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:max_cache_files]
    all_links: list[tuple[str, str]] = []
    seen: set[str] = set()
    for md_path in md_files:
        try:
            text = md_path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        idx = text.rfind("## Extracted Links")
        if idx == -1:
            continue
        for line in text[idx:].splitlines():
            lm = _MD_LINK_LINE_RE.match(line)
            if not lm:
                continue
            title, url = lm.group(1).strip(), lm.group(2).strip()
            if url in seen:
                continue
            seen.add(url)
            all_links.append((title, url))

    if query.strip() and len(all_links) > max_links:
        from rapidfuzz import fuzz

        q_low = query.strip().lower()
        all_links.sort(
            key=lambda item: 0.75 * fuzz.token_set_ratio(q_low, item[0].lower())
            + 0.25 * fuzz.partial_ratio(item[0].lower(), q_low),
            reverse=True,
        )
    return all_links[:max_links]


def resolve_cached_link(
    query: str,
    workspace_dir: Path,
    min_score: float = 64.0,
    max_cache_files: int = 8,
) -> tuple[str, str] | None:
    """
    Match a follow-up user query (tolerating Hungarian inflections, typos like 'telefons'/'halllgattaék',
    and reversed word order) against `## Extracted Links` in recent `_web_cache/*.md` files.
    """
    q = (query or "").strip()
    if len(q) < 10:
        return None
    links = list_recent_cached_links(workspace_dir, max_links=300, max_cache_files=max_cache_files)
    if not links:
        return None

    from rapidfuzz import fuzz

    q_low = q.lower()
    q_words = [
        w for w in re.findall(r"[a-zA-ZáéíóöőúüűÁÉÍÓÖŐÚÜŰ0-9]{3,}", q_low)
        if w not in _LINK_STOPWORDS
    ]
    if len(q_words) < 2:
        return None

    best_score = 0.0
    best_match: tuple[str, str] | None = None

    for title, url in links:
        t_low = title.lower()
        t_words = [
            w for w in re.findall(r"[a-zA-ZáéíóöőúüűÁÉÍÓÖŐÚÜŰ0-9]{3,}", t_low)
            if w not in _LINK_STOPWORDS
        ]
        if not t_words:
            continue
        # Fuzzy word-level overlap handles Hungarian suffixes & minor typos ("telefons" <-> "telefon")
        fuzzy_hits = 0
        for qw in set(q_words):
            if any(fuzz.ratio(qw, tw) >= 75 or (len(qw) >= 5 and (qw[:5] in tw or tw[:5] in qw)) for tw in t_words):
                fuzzy_hits += 1
        if fuzzy_hits < 2:
            continue
        score = 0.75 * fuzz.token_set_ratio(q_low, t_low) + 0.25 * fuzz.partial_ratio(t_low, q_low)
        if fuzzy_hits >= 3:
            score += 6.0
        if score > best_score:
            best_score = score
            best_match = (title, url)

    if best_match is not None and best_score >= min_score:
        return best_match
    return None


def _extract_html_title(raw_html: str) -> str:
    m = _TITLE_RE.search(raw_html)
    if not m:
        return ""
    title = html_lib.unescape(_TAG_RE.sub("", m.group(1)))
    return re.sub(r"\s+", " ", title).strip()


def html_to_clean_markdown(raw_html: str, url: str = "") -> tuple[str, str]:
    """
    Extract main article content and title from raw HTML as clean Markdown.
    Uses trafilatura (with tables + headings preserved) and falls back cleanly if needed.
    """
    html_title = _extract_html_title(raw_html)
    title = html_title
    is_homepage = (urlparse(url).path or "").strip("/") == "" if url else False
    body = ""
    try:
        import trafilatura

        meta = trafilatura.extract_metadata(raw_html, default_url=url or None)
        if not is_homepage and meta and getattr(meta, "title", None):
            title = str(meta.title).strip() or title
        elif not title and meta and getattr(meta, "title", None):
            title = str(meta.title).strip()

        extracted = trafilatura.extract(
            raw_html,
            url=url or None,
            output_format="markdown",
            include_tables=True,
            include_formatting=True,
            include_links=False,
            include_comments=False,
            favor_recall=True,
        )
        if extracted and extracted.strip():
            body = extracted.strip()
    except Exception:
        body = ""

    if not body:
        # Fallback: strip scripts/styles/tags
        cleaned = re.sub(r"<(script|style|noscript)[^>]*>.*?</\1>", " ", raw_html, flags=re.IGNORECASE | re.DOTALL)
        cleaned = html_lib.unescape(_TAG_RE.sub("\n", cleaned))
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        body = "\n\n".join(lines)

    if not title:
        title = urlparse(url).path.strip("/").split("/")[-1] or urlparse(url).netloc or "Web Page"
        title = unquote(title).replace("_", " ")

    return title, body


_JS_REQUIRED_MARKERS = (
    "enable javascript",
    "javascript is required",
    "javascript must be enabled",
    "please turn javascript on",
    "noscript",
    '<div id="root"></div>',
    '<div id="app"></div>',
    '<div id="__next"></div>',
)


def _looks_like_js_shell(raw_html: str, extracted_body: str) -> bool:
    """Detect client-rendered SPAs or empty JS shells that need a real headless browser."""
    body_clean = (extracted_body or "").strip()
    if len(body_clean) < 350:
        return True
    low_body = body_clean.lower()
    if any(m in low_body for m in ("enable javascript", "javascript is required", "javascript must be enabled")):
        return True
    low_html = (raw_html or "").lower()
    if len(body_clean) < 900 and any(m in low_html for m in ('<div id="root"></div>', '<div id="app"></div>', '<div id="__next"></div>')):
        return True
    return False


def _fetch_html_with_playwright(safe_url: str, timeout_ms: int = 20000) -> tuple[str, str, str]:
    """
    Render a public URL in headless system Edge/Chrome via Playwright (0 MB VRAM)
    so client-side JavaScript executes before extracting content.
    Returns `(final_url, rendered_html, inner_text)`.
    """
    from playwright.sync_api import sync_playwright
    from qwen_ide.web_smoke_test import _launch_browser

    with sync_playwright() as pw:
        browser = _launch_browser(pw)
        try:
            ctx = browser.new_context(
                viewport={"width": 1280, "height": 800},
                locale="en-US",
                user_agent=(
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                ),
            )
            page = ctx.new_page()
            page.goto(safe_url, wait_until="domcontentloaded", timeout=timeout_ms)
            try:
                page.wait_for_load_state("networkidle", timeout=6000)
            except Exception:
                pass
            page.wait_for_timeout(600)
            final_url = validate_public_url(page.url)
            rendered_html = page.content() or ""
            try:
                inner_text = page.evaluate("() => (document.body && document.body.innerText) ? document.body.innerText : ''") or ""
            except Exception:
                inner_text = ""
            ctx.close()
            return final_url, rendered_html, str(inner_text).strip()
        finally:
            browser.close()


def fetch_url_to_markdown(url: str, timeout: float = 20.0, use_browser: str = "auto") -> WebPageResult:
    """
    Download a public URL and convert its main content into structured Markdown.
    `use_browser`:
      - "auto" (default): fast HTTP fetch first; automatically falls back to headless Playwright
        browser rendering when client-side JavaScript is required or HTTP returns sparse/blocked HTML.
      - "always": render directly in headless Playwright browser.
      - "never": HTTP fetch only.
    """
    safe_url = validate_public_url(url)
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,text/markdown,text/plain;q=0.9,*/*;q=0.5",
        "Accept-Language": "en,hu;q=0.9",
    }

    final_url = safe_url
    title = ""
    body = ""
    raw_text = ""
    best_html = ""
    ctype = ""
    rendered_by_browser = False
    http_error: Exception | None = None

    if use_browser != "always":
        try:
            with httpx.Client(follow_redirects=True, timeout=timeout, headers=headers) as client:
                with client.stream("GET", safe_url) as resp:
                    resp.raise_for_status()
                    final_url = validate_public_url(str(resp.url))
                    ctype = (resp.headers.get("content-type") or "").lower()
                    if ctype and not any(
                        t in ctype for t in ("text/html", "application/xhtml+xml", "text/plain", "text/markdown")
                    ):
                        raise ValueError(f"Unsupported content-type for web ingest: {ctype}")

                    chunks: list[bytes] = []
                    total = 0
                    for chunk in resp.iter_bytes():
                        total += len(chunk)
                        if total > MAX_DOWNLOAD_BYTES:
                            raise ValueError(f"Page exceeds maximum size limit ({MAX_DOWNLOAD_BYTES // 1_000_000} MB).")
                        chunks.append(chunk)

                    raw_bytes = b"".join(chunks)
                    encoding = resp.encoding or "utf-8"
                    raw_text = raw_bytes.decode(encoding, errors="replace")

            if "text/plain" in ctype or "text/markdown" in ctype:
                title = unquote(urlparse(final_url).path.strip("/").split("/")[-1] or urlparse(final_url).netloc)
                body = raw_text.strip()
            else:
                title, body = html_to_clean_markdown(raw_text, url=final_url)
                best_html = raw_text
        except Exception as exc:
            http_error = exc

    need_browser = (
        use_browser == "always"
        or (
            use_browser == "auto"
            and (
                http_error is not None
                or ("text/plain" not in ctype and "text/markdown" not in ctype and _looks_like_js_shell(raw_text, body))
            )
        )
    )

    if need_browser:
        try:
            b_final, b_html, b_text = _fetch_html_with_playwright(safe_url, timeout_ms=int(timeout * 1000))
            b_title, b_body = html_to_clean_markdown(b_html, url=b_final)
            if len(b_body.strip()) < len(b_text.strip()) * 0.45 and len(b_text.strip()) >= 120:
                # Trafilatura sometimes drops SPA app content; keep clean visible text from the browser
                b_body = re.sub(r"\n{3,}", "\n\n", b_text.strip())
            if len(b_body.strip()) > len(body.strip()):
                final_url = b_final
                title = b_title or title
                body = b_body
                best_html = b_html
                rendered_by_browser = True
                http_error = None
        except Exception:
            if http_error is not None and not body.strip():
                raise http_error

    if http_error is not None and not body.strip():
        raise http_error

    if not body or len(body.strip()) < 40:
        raise ValueError("Could not extract readable text from the page (it may require login or anti-bot verification).")

    today_str = datetime.now().strftime("%Y-%m-%d")
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    fetch_note = f"{fetched_at} (Headless Browser)" if rendered_by_browser else fetched_at
    links = extract_page_links(best_html, final_url) if best_html else []
    links_section = ""
    if links:
        links_section = "\n\n---\n\n## Extracted Links\n" + "\n".join(f"- [{t}]({u})" for t, u in links) + "\n"
    md = (
        f"# [{today_str}] {title}\n\n"
        f"> **Source URL:** {final_url}\n"
        f"> **Fetched:** {fetch_note}\n\n"
        f"---\n\n"
        f"{body}\n"
        f"{links_section}"
    )
    return WebPageResult(
        url=safe_url,
        final_url=final_url,
        title=title,
        markdown=md,
        chars=len(md),
        rendered_by_browser=rendered_by_browser,
    )


def ingest_url_into_workspace(
    url: str,
    workspace_dir: Path,
    store: Any,
    force_refresh: bool = False,
) -> WebIngestResult:
    """
    Fetch a public URL, save clean Markdown into `<workspace>/_web_cache/<slug>.md`,
    and immediately run incremental indexing so HybridStore (FTS + Vectors + DocMap) has it ready.
    """
    safe_url = validate_public_url(url)
    cache_dir = Path(workspace_dir) / WEB_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    filename = slugify_url(safe_url)
    target = cache_dir / filename
    rel_path = f"{WEB_CACHE_DIR}/{filename}"

    cached = False
    title = ""
    chars = 0
    md_text = ""
    rendered_by_browser = False

    if target.exists() and not force_refresh:
        existing = target.read_text(encoding="utf-8", errors="ignore")
        if len(existing.strip()) > 60:
            cached = True
            md_text = existing
            chars = len(existing)
            first_line = existing.splitlines()[0].lstrip("#").strip() if existing.splitlines() else filename
            title = first_line or filename
            rendered_by_browser = "(Headless Browser)" in existing[:400]

    if not cached:
        page = fetch_url_to_markdown(safe_url)
        target.write_text(page.markdown, encoding="utf-8")
        md_text = page.markdown
        title = page.title
        chars = page.chars
        rendered_by_browser = page.rendered_by_browser

    # Incremental index: only hashes/embeds new or changed files (fast!)
    stats = store.index_workspace(force=False)
    return WebIngestResult(
        url=safe_url,
        rel_path=rel_path,
        title=title,
        chars=chars,
        cached=cached,
        indexed_chunks=int(stats.get("chunks_indexed", 0) or 0),
        markdown=md_text,
        rendered_by_browser=rendered_by_browser,
    )
