"""Web pages added by URL: fetch one page, keep its main content, and index it like any other document.

A page is a snapshot taken when it is added. Its `source_id` is the page's canonical URL, which no file source
reports, so a sync never deletes it. Its path is `/web/<host>/<url path>`, so `list_documents` and search filters
find web pages by prefix. Its content hash is a hash of the main content, not of the whole response, so adding a
page again is a no-op unless the article itself changed (ads and nonces change on every request).

Only the main content is extracted: the `<article>`, else `<main>`, else the body, without navigation, headers,
footers, forms, scripts and comment sections. The result goes through the same Docling extractor as an HTML file
from the source, so tables and headings come out the same way.
"""

import hashlib
import json
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx
from bs4 import BeautifulSoup, Tag

from alexandria_core.models import Document, DocumentMetadata
from alexandria_core.protocols import DocumentStore, Embedder, Extractor
from alexandria_ingest.boilerplate import BoilerplateRules
from alexandria_ingest.pipeline import IndexedDocument, index_document, warn_about_invalid_formulas

log = logging.getLogger(__name__)

USER_AGENT = "Mozilla/5.0 (compatible; Alexandria/0.1; +https://github.com/tingiskhan/alexandria)"
"""Identifies the fetcher honestly. Sites that block it can still be added by saving the page into the source."""

MAX_BYTES = 20 * 1024 * 1024
TIMEOUT_SECONDS = 30.0

# Elements that are never the article itself.
_DROPPED_TAGS = ("script", "style", "noscript", "template", "nav", "header", "footer", "aside", "form", "iframe", "svg")
# Class or id words that mark comments, share buttons, related posts and the like inside an article.
_DROPPED_WORDS = re.compile(
    r"(?:^|[\s_-])(?:comments?|respond|share|sharing|social|related|sidebar|newsletter|subscribe|cookie|banner|"
    r"breadcrumbs?|pagination|nav|navigation|menu|widget|advert|ads?|promo)(?:$|[\s_-])",
    re.IGNORECASE,
)
_URL_DATE = re.compile(r"/((?:19|20)\d{2})/(?:0?[1-9]|1[0-2])/")
_YEAR = re.compile(r"\b(1[89]\d{2}|2\d{3})\b")


class WebPageError(Exception):
    """The URL can't be ingested: not http(s), not HTML, too large, or the server refused it."""


@dataclass(frozen=True)
class WebPage:
    """A fetched page, reduced to what gets indexed."""

    url: str  # canonical URL: the source_id
    html: bytes  # the main content, as a small HTML document
    metadata: DocumentMetadata

    @property
    def path(self) -> str:
        """The document's path: `/web/<host>/<url path>`."""
        return web_path(self.url)

    @property
    def content_hash(self) -> str:
        """SHA-256 of the main content, so a re-fetch of an unchanged article is recognised."""
        return hashlib.sha256(self.html).hexdigest()


def make_web_client() -> httpx.Client:
    """The HTTP client for fetching pages: follows redirects, identifies itself, times out."""
    return httpx.Client(
        follow_redirects=True,
        timeout=TIMEOUT_SECONDS,
        headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.1"},
    )


def fetch(url: str, client: httpx.Client, max_bytes: int = MAX_BYTES) -> tuple[str, bytes]:
    """Download a page. Returns the URL after redirects and the body.

    Raises:
        WebPageError: if the URL isn't http(s), the response isn't 2xx HTML, or the body exceeds `max_bytes`.
    """
    if urlsplit(url).scheme not in ("http", "https") or not urlsplit(url).netloc:
        raise WebPageError(f"Not an http(s) URL: {url!r}")
    try:
        with client.stream("GET", url) as response:
            if not response.is_success:
                raise WebPageError(f"{url}: HTTP {response.status_code} {response.reason_phrase}")
            content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
            if content_type not in ("text/html", "application/xhtml+xml"):
                raise WebPageError(f"{url}: not an HTML page ({content_type or 'no content type'})")
            body = bytearray()
            for part in response.iter_bytes():
                body += part
                if len(body) > max_bytes:
                    raise WebPageError(f"{url}: larger than {max_bytes} bytes")
            return str(response.url), bytes(body)
    except httpx.HTTPError as error:
        raise WebPageError(f"{url}: {type(error).__name__}: {error}") from error


def read_web_page(url: str, content: bytes) -> WebPage:
    """Reduce a fetched page to its canonical URL, main content and metadata."""
    soup = BeautifulSoup(content, "html.parser")
    canonical = _canonical_url(soup, url)
    metadata = DocumentMetadata(
        title=_title(soup) or web_path(canonical).rsplit("/", 1)[-1] or urlsplit(canonical).netloc,
        authors=_authors(soup),
        year=_year(soup, canonical),
        doc_type="web",
    )
    return WebPage(url=canonical, html=_main_content(soup, metadata.title), metadata=metadata)


def web_path(url: str) -> str:
    """`https://example.com/blog/post/?q=1` → `/web/example.com/blog/post`. Query and fragment are left out."""
    parts = urlsplit(url)
    path = "/".join(segment for segment in parts.path.split("/") if segment)
    return f"/web/{parts.netloc.lower()}" + (f"/{path}" if path else "")


def prepare_web_page(
    url: str,
    *,
    client: httpx.Client,
    extractor: Extractor,
    embedder: Embedder,
    store: DocumentStore,
    max_tokens: int,
    boilerplate: BoilerplateRules | None = None,
) -> IndexedDocument | None:
    """Fetch → main content → extract → chunk → embed. Writes nothing. None when the stored snapshot is current.

    Raises:
        WebPageError: if the page can't be fetched (see `fetch`).
    """
    final_url, content = fetch(url, client)
    page = read_web_page(final_url, content)
    if store.content_hash(page.url) == page.content_hash:
        return None
    pages = extractor.extract(page.html, "page.html")
    warn_about_invalid_formulas(page.path, pages)
    document = Document(
        source_id=page.url,
        path=page.path,
        metadata=page.metadata,
        content_hash=page.content_hash,
        pages=tuple(pages),
    )
    return index_document(document, embedder=embedder, store=store, max_tokens=max_tokens, boilerplate=boilerplate)


def _canonical_url(soup: BeautifulSoup, url: str) -> str:
    """`<link rel=canonical>` if it is an http(s) URL on the same site, else `url`; without the fragment."""
    link = soup.find("link", rel="canonical")
    href = link.get("href") if isinstance(link, Tag) else None
    if isinstance(href, str) and href.strip():
        candidate = urljoin(url, href.strip())
        same_site = urlsplit(candidate).netloc.lower().removeprefix("www.") == urlsplit(
            url
        ).netloc.lower().removeprefix("www.")
        if urlsplit(candidate).scheme in ("http", "https") and same_site:
            url = candidate
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc.lower(), parts.path or "/", parts.query, ""))


def _meta(soup: BeautifulSoup, *names: str) -> Iterator[str]:
    """The non-empty `content` of `<meta>` tags with any of these `name`s or `property`s, in document order."""
    wanted = {n.lower() for n in names}
    for tag in soup.find_all("meta"):
        key = str(tag.get("property") or tag.get("name") or "").lower()
        content = tag.get("content")
        if key in wanted and isinstance(content, str) and content.strip():
            yield content.strip()


def _json_ld(soup: BeautifulSoup) -> Iterator[dict]:
    """Every JSON-LD object on the page, `@graph` members included."""
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or "")
        except ValueError:
            continue
        stack = data if isinstance(data, list) else [data]
        while stack:
            item = stack.pop(0)
            if isinstance(item, dict):
                yield item
                stack.extend(item.get("@graph", []) if isinstance(item.get("@graph"), list) else [])


def _article(soup: BeautifulSoup) -> Tag:
    """The element holding the article: the first `<article>`, else `<main>`, else the body."""
    return soup.find("article") or soup.find("main") or soup.find(True, role="main") or soup.body or soup


def _title(soup: BeautifulSoup) -> str | None:
    """The page's own title tags, else the article's heading, else `<title>` (which often ends in the site name)."""
    for title in _meta(soup, "citation_title", "og:title", "twitter:title"):
        return title
    heading = _article(soup).find("h1") or soup.find("h1")
    if heading is not None and (text := heading.get_text(" ", strip=True)):
        return text
    if soup.title and soup.title.string and soup.title.string.strip():
        return soup.title.string.strip()
    return None


def _authors(soup: BeautifulSoup) -> tuple[str, ...]:
    names = list(_meta(soup, "citation_author", "author", "article:author", "dc.creator"))
    if not names:  # microdata, as WordPress themes write it
        for author in _article(soup).find_all(True, itemprop="author"):
            name = author.find(True, itemprop="name") or author
            names.append(name.get_text(" ", strip=True))
    if not names:
        for item in _json_ld(soup):
            author = item.get("author")
            for person in author if isinstance(author, list) else [author]:
                if isinstance(person, dict) and isinstance(person.get("name"), str):
                    names.append(person["name"].strip())
                elif isinstance(person, str):
                    names.append(person.strip())
            if names:
                break
    # article:author is often a profile URL rather than a name.
    return tuple(dict.fromkeys(n for n in names if n and not n.startswith(("http://", "https://"))))


def _year(soup: BeautifulSoup, url: str) -> int | None:
    """The publication year: from date tags, else the article's `<time>`, else a `/2023/04/` in the URL."""
    dates = list(_meta(soup, "citation_publication_date", "article:published_time", "citation_date", "dc.date"))
    dates += [str(item["datePublished"]) for item in _json_ld(soup) if item.get("datePublished")]
    article = _article(soup)
    published = article.find(True, itemprop="datePublished")
    if isinstance(published, Tag):
        dates.append(str(published.get("content") or published.get("datetime") or published.get_text()))
    time = article.find("time", datetime=True)  # only inside the article: comments have times too
    if isinstance(time, Tag):
        dates.append(str(time["datetime"]))
    if match := _URL_DATE.search(urlsplit(url).path):
        dates.append(match.group(1))
    for date in dates:
        if (match := _YEAR.search(date)) and int(match.group(1)) <= datetime.now(UTC).year + 1:
            return int(match.group(1))
    return None


def _main_content(soup: BeautifulSoup, title: str) -> bytes:
    """The article as a small HTML document with the title as its first heading."""
    root = _article(soup)
    for tag in root.find_all(_DROPPED_TAGS):
        tag.decompose()
    total = len(root.get_text(" ", strip=True))
    for tag in root.find_all(True):
        if tag.decomposed:
            continue
        words = " ".join([*(tag.get("class") or []), str(tag.get("id") or "")])
        # A wrapper such as <div class="has-sidebar"> holds the article itself: keep anything with most of the text.
        if _DROPPED_WORDS.search(words) and len(tag.get_text(" ", strip=True)) < total / 2:
            tag.decompose()
    heading = "" if root.find("h1") else f"<h1>{_escape(title)}</h1>"
    body = root.decode_contents()
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'></head><body>{heading}{body}</body></html>".encode()


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
