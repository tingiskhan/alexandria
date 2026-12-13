import httpx
import pytest

from alexandria_core.models import Document, DocumentMetadata, Page
from alexandria_ingest.extract import DoclingExtractor
from alexandria_ingest.pipeline import IndexedDocument
from alexandria_ingest.web import (
    USER_AGENT,
    WebPageError,
    fetch,
    prepare_web_page,
    read_web_page,
    web_path,
)

from .fakes import FakeEmbedder, InMemoryStore

URL = "https://blog.example/2023/04/03/forecasting-notes/"

# Shaped like a WordPress post: the article sits between site navigation and a comment section, and its header
# holds the title, a comment count and a microdata byline. The only dates are in the URL and on the comments.
POST = f"""<!DOCTYPE html>
<html><head>
<title>Forecasting notes – Example Blog</title>
<link rel="canonical" href="{URL}">
<script>var tracking = 1;</script>
</head><body class="has-sidebar">
<header class="site-header"><nav><a href="/">Home</a><a href="/about">About</a></nav></header>
<main id="main">
<article class="post type-post">
  <header class="entry-header">
    <h1 class="entry-title">Forecasting notes</h1>
    <div class="entry-meta"><span class="comments-link"><a href="#comments">3 Comments</a></span> / By
      <span class="posted-by vcard author" itemprop="author" itemscope>
        <a rel="author" href="/author/jane/"><span class="author-name" itemprop="name"> Jane Doe </span></a>
      </span>
    </div>
  </header>
  <div class="entry-content">
    <p>Ensembles of simple models beat a single complex one on most series.</p>
    <h2>Results</h2>
    <table><tr><th>Model</th><th>Score</th></tr><tr><td>Ensemble</td><td>0.15</td></tr></table>
    <div class="sharedaddy sd-sharing"><a href="#">Share on X</a></div>
  </div>
</article>
<nav class="post-navigation"><a href="/older">Older post</a></nav>
<div id="comments" class="comments-area">
  <article class="comment"><time datetime="2024-01-08T04:20:07+00:00">January 8, 2024</time><p>Great post!</p></article>
  <form class="comment-form"><textarea></textarea></form>
</div>
</main>
<aside class="sidebar"><p>Subscribe to the newsletter</p></aside>
<footer>© Example Blog</footer>
</body></html>"""


def html_response(
    body: str | bytes, status: int = 200, content_type: str = "text/html; charset=utf-8"
) -> httpx.Response:
    return httpx.Response(status, headers={"content-type": content_type}, content=body)


def client_for(*pages: tuple[str, httpx.Response]) -> httpx.Client:
    """A client that serves `pages` by URL and 404s the rest, and checks the user agent."""
    served = dict(pages)

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.headers["user-agent"] == USER_AGENT
        return served.get(str(request.url), httpx.Response(404))

    return httpx.Client(
        transport=httpx.MockTransport(handle), follow_redirects=True, headers={"User-Agent": USER_AGENT}
    )


def test_a_post_is_reduced_to_its_article() -> None:
    page = read_web_page(URL, POST.encode())
    html = page.html.decode()

    assert page.url == URL
    assert page.path == "/web/blog.example/2023/04/03/forecasting-notes"
    assert "Ensembles of simple models" in html
    assert "<table>" in html
    for noise in ("Home", "About", "Older post", "Great post", "Share on X", "newsletter", "© Example", "tracking"):
        assert noise not in html, noise


def test_a_post_without_date_tags_reads_metadata_from_its_heading_byline_and_url() -> None:
    page = read_web_page(URL, POST.encode())

    # The heading, not the <title> with the site name; 2023 from the URL, not 2024 from a comment.
    assert page.metadata == DocumentMetadata(
        title="Forecasting notes", authors=("Jane Doe",), year=2023, doc_type="web"
    )
    assert page.html.decode().count("<h1>Forecasting notes</h1>") == 1  # the dropped header's title is put back


def test_metadata_tags_win() -> None:
    html = b"""<html><head>
    <meta property="og:title" content="The Real Title">
    <meta name="author" content="Ada Lovelace">
    <meta property="article:published_time" content="2019-05-01T10:00:00Z">
    </head><body><h1>Something else</h1><p>Text</p></body></html>"""

    page = read_web_page("https://news.example/story?id=7#top", html)

    assert page.metadata == DocumentMetadata(
        title="The Real Title", authors=("Ada Lovelace",), year=2019, doc_type="web"
    )
    assert page.url == "https://news.example/story?id=7"
    assert page.path == "/web/news.example/story"


def test_json_ld_gives_authors_and_year() -> None:
    html = b"""<html><head><script type="application/ld+json">
    {"@context": "https://schema.org", "@graph": [{"@type": "WebSite"},
     {"@type": "Article", "author": [{"name": "Grace Hopper"}, {"name": "Alan Turing"}],
      "datePublished": "2021-02-03"}]}
    </script></head><body><article><h1>Title</h1><p>Text</p></article></body></html>"""

    page = read_web_page("https://example.org/a", html)

    assert page.metadata.authors == ("Grace Hopper", "Alan Turing")
    assert page.metadata.year == 2021


def test_a_canonical_url_on_another_site_is_ignored() -> None:
    html = b'<html><head><link rel="canonical" href="https://elsewhere.example/x"></head><body><p>x</p></body></html>'

    assert read_web_page("https://example.org/a", html).url == "https://example.org/a"


def test_a_page_without_any_title_is_named_after_its_url() -> None:
    assert read_web_page("https://example.org/notes/day-one", b"<p>x</p>").metadata.title == "day-one"
    assert read_web_page("https://example.org/", b"<p>x</p>").metadata.title == "example.org"


def test_the_content_hash_ignores_what_changes_outside_the_article() -> None:
    other_ad = POST.replace("Subscribe to the newsletter", "Buy shoes").replace("tracking = 1", "tracking = 2")
    edited = POST.replace("most series", "nearly all series")

    original = read_web_page(URL, POST.encode()).content_hash
    assert read_web_page(URL, other_ad.encode()).content_hash == original
    assert read_web_page(URL, edited.encode()).content_hash != original


def test_web_path() -> None:
    assert web_path("https://Example.com/blog//post/?q=1#x") == "/web/example.com/blog/post"
    assert web_path("http://example.com") == "/web/example.com"


def test_fetch_follows_redirects_and_returns_the_final_url() -> None:
    client = client_for(
        ("https://example.org/old", httpx.Response(301, headers={"location": "https://example.org/new"})),
        ("https://example.org/new", html_response("<p>hi</p>")),
    )

    assert fetch("https://example.org/old", client) == ("https://example.org/new", b"<p>hi</p>")


@pytest.mark.parametrize(
    ("url", "response", "message"),
    [
        ("ftp://example.org/a", html_response(""), "Not an http"),
        ("https://example.org/a", httpx.Response(403), "HTTP 403"),
        ("https://example.org/a", html_response(b"%PDF", content_type="application/pdf"), "not an HTML page"),
        ("https://example.org/a", html_response(b"x" * 101), "larger than 100 bytes"),
    ],
)
def test_fetch_refuses(url: str, response: httpx.Response, message: str) -> None:
    with pytest.raises(WebPageError, match=message):
        fetch(url, client_for((url, response)), max_bytes=100)


def test_fetch_reports_a_network_error() -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(WebPageError, match="ConnectError"):
        fetch("https://example.org/a", httpx.Client(transport=httpx.MockTransport(fail)))


@pytest.fixture(scope="module")
def docling() -> DoclingExtractor:
    return DoclingExtractor({"html"})


def test_prepare_web_page_extracts_embeds_and_skips_an_unchanged_page(docling: DoclingExtractor) -> None:
    store, client = InMemoryStore(), client_for((URL, html_response(POST)))

    def prepare() -> object:
        return prepare_web_page(
            URL, client=client, extractor=docling, embedder=FakeEmbedder(), store=store, max_tokens=500
        )

    indexed = prepare()
    assert isinstance(indexed, IndexedDocument)
    assert indexed.document.source_id == URL
    assert indexed.document.metadata.doc_type == "web"
    [page] = indexed.document.pages
    assert page.markdown.startswith("# Forecasting notes")
    assert "| Ensemble |    0.15 |" in page.markdown
    assert "Great post" not in page.markdown
    assert indexed.chunks

    store.upsert_document(indexed.document, list(indexed.chunks))
    assert prepare() is None


def test_a_page_with_the_text_of_a_stored_file_is_a_duplicate(docling: DoclingExtractor) -> None:
    store, client = InMemoryStore(), client_for((URL, html_response(POST)))
    first = prepare_web_page(
        URL, client=client, extractor=docling, embedder=FakeEmbedder(), store=store, max_tokens=500
    )
    assert first is not None
    saved = Document(
        "/saved/notes.html", "/saved/notes.html", DocumentMetadata(title="notes"), "h", first.document.pages
    )
    store.upsert_document(saved, [])

    again = prepare_web_page(
        URL.replace("forecasting", "Forecasting"),
        client=client_for((URL.replace("forecasting", "Forecasting"), html_response(POST))),
        extractor=docling,
        embedder=FakeEmbedder(),
        store=store,
        max_tokens=500,
    )

    assert again is not None
    assert again.duplicate_of == store.documents["/saved/notes.html"].id
    assert again.chunks == ()


def test_deleting_a_web_page_leaves_pages_below_its_url() -> None:
    store = InMemoryStore()
    for url in ("https://example.org/blog", "https://example.org/blog/post"):
        store.upsert_document(Document(url, web_path(url), DocumentMetadata(title=url), "h", (Page(1, url),)), [])

    store.delete_document("https://example.org/blog")

    assert list(store.documents) == ["https://example.org/blog/post"]
