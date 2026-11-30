import io
import os
from datetime import UTC, datetime
from pathlib import Path

import pypdfium2 as pdfium
import pytest
from PIL import Image

from alexandria_core.models import DocumentMetadata, DocumentSummary
from alexandria_mcp.page_images import OriginalCache, PageImageError, PageImages

from .fakes import FakeOriginals, FakeStore

A4 = (595, 842)  # points
LANDSCAPE = (842, 595)


def pdf(*sizes: tuple[int, int]) -> bytes:
    document = pdfium.PdfDocument.new()
    for width, height in sizes:
        document.new_page(width, height)
    buffer = io.BytesIO()
    document.save(buffer)
    document.close()
    return buffer.getvalue()


def image(size: tuple[int, int], frames: int = 1, image_format: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    first, *rest = [Image.new("RGB", size, (n * 40, 0, 0)) for n in range(frames)]
    first.save(buffer, format=image_format, save_all=bool(rest), append_images=rest)
    return buffer.getvalue()


def document(path: str, page_count: int, content_hash: str = "h1", document_id: int = 7) -> DocumentSummary:
    return DocumentSummary(
        id=document_id,
        source_id=path.lower(),
        content_hash=content_hash,
        metadata=DocumentMetadata(title="Report"),
        path=path,
        page_count=page_count,
        ingested_at=datetime(2026, 11, 1, tzinfo=UTC),
    )


def sizes(pngs: list[bytes]) -> list[tuple[int, int]]:
    result = []
    for png in pngs:
        with Image.open(io.BytesIO(png)) as opened:
            assert opened.format == "PNG"
            result.append(opened.size)
    return result


def renderer(
    tmp_path: Path, path: str, content: bytes, page_count: int, current_hash: str | None = "h1"
) -> tuple[PageImages, FakeOriginals]:
    originals = FakeOriginals(files={path.lower(): content})
    if current_hash is not None:
        originals.hashes[path.lower()] = current_hash
    store = FakeStore(documents=[document(path, page_count)])
    return PageImages(store, originals, OriginalCache(tmp_path / "cache", 10_000_000)), originals


# --- PageImages -----------------------------------------------------------------------------------------------


def test_renders_pdf_pages_with_the_long_side_fixed(tmp_path: Path) -> None:
    pages, _ = renderer(tmp_path, "/Reports/Q3.pdf", pdf(A4, LANDSCAPE, A4), page_count=3)

    portrait, landscape = sizes(pages.render(7, 1, 2))

    assert portrait[1] == 1500
    assert portrait[0] == pytest.approx(1500 * 595 / 842, abs=2)
    assert landscape[0] == 1500
    assert landscape[1] == pytest.approx(1500 * 595 / 842, abs=2)


def test_downloads_an_original_once_and_serves_it_from_the_cache(tmp_path: Path) -> None:
    pages, originals = renderer(tmp_path, "/a.pdf", pdf(A4, A4), page_count=2)

    pages.render(7, 1, 1)
    pages.render(7, 2, 2)

    assert originals.downloads == ["/a.pdf"]


def test_a_changed_source_file_is_not_rendered(tmp_path: Path) -> None:
    pages, originals = renderer(tmp_path, "/a.pdf", pdf(A4), page_count=1, current_hash="h2")

    with pytest.raises(PageImageError, match="changed in the source since it was ingested"):
        pages.render(7, 1, 1)
    assert originals.downloads == []


def test_a_deleted_source_file_is_reported(tmp_path: Path) -> None:
    pages, _ = renderer(tmp_path, "/a.pdf", pdf(A4), page_count=1, current_hash=None)

    with pytest.raises(PageImageError, match="no longer exists"):
        pages.render(7, 1, 1)


@pytest.mark.parametrize(
    ("document_id", "path", "pages", "message"),
    [
        (99, "/a.pdf", (1, 1), "No document 99"),
        (7, "/notes.docx", (1, 1), r"only available for PDFs and images, not \.docx files"),
        (7, "/README", (1, 1), "not this files"),
        (7, "/a.pdf", (2, 3), "Document 7 has 2 pages"),
    ],
)
def test_rejects_what_cant_be_rendered(
    tmp_path: Path, document_id: int, path: str, pages: tuple[int, int], message: str
) -> None:
    page_images, originals = renderer(tmp_path, path, pdf(A4, A4), page_count=2)

    with pytest.raises(PageImageError, match=message):
        page_images.render(document_id, *pages)
    assert originals.downloads == []


def test_a_file_with_fewer_pages_than_stored_is_reported(tmp_path: Path) -> None:
    pages, _ = renderer(tmp_path, "/a.pdf", pdf(A4), page_count=3)

    with pytest.raises(PageImageError, match="The file has 1 pages"):
        pages.render(7, 2, 2)


def test_renders_an_image_file_shrunk_to_the_long_side(tmp_path: Path) -> None:
    pages, _ = renderer(tmp_path, "/scan.jpg", image((3000, 2000), image_format="JPEG"), page_count=1)

    assert sizes(pages.render(7, 1, 1)) == [(1500, 1000)]


def test_small_images_are_not_enlarged(tmp_path: Path) -> None:
    pages, _ = renderer(tmp_path, "/chart.png", image((400, 300)), page_count=1)

    assert sizes(pages.render(7, 1, 1)) == [(400, 300)]


def test_a_multi_page_tiff_has_a_page_per_frame(tmp_path: Path) -> None:
    tiff = image((200, 100), frames=3, image_format="TIFF")
    pages, _ = renderer(tmp_path, "/fax.tiff", tiff, page_count=3)

    assert sizes(pages.render(7, 2, 3)) == [(200, 100), (200, 100)]


def test_an_image_with_fewer_frames_than_stored_pages_is_reported(tmp_path: Path) -> None:
    pages, _ = renderer(tmp_path, "/fax.tiff", image((200, 100), frames=3, image_format="TIFF"), page_count=4)

    with pytest.raises(PageImageError, match="The file has 3 pages"):
        pages.render(7, 4, 4)


# --- OriginalCache --------------------------------------------------------------------------------------------


def test_cache_round_trip_and_keys_per_version(tmp_path: Path) -> None:
    cache = OriginalCache(tmp_path, 100)
    old, new = OriginalCache.key("/a.pdf", "h1"), OriginalCache.key("/a.pdf", "h2")

    assert cache.get(old) is None
    cache.put(old, b"version 1")

    assert cache.get(old) == b"version 1"
    assert old != new
    assert cache.get(new) is None


def test_cache_evicts_the_least_recently_used_first(tmp_path: Path) -> None:
    cache = OriginalCache(tmp_path, 25)
    cache.put("a", b"a" * 10)
    cache.put("b", b"b" * 10)
    os.utime(tmp_path / "a", (1, 1))
    os.utime(tmp_path / "b", (2, 2))
    assert cache.get("a") is not None  # a use: a is now the most recent

    cache.put("c", b"c" * 10)

    assert cache.get("b") is None
    assert cache.get("a") == b"a" * 10
    assert cache.get("c") == b"c" * 10
    assert cache.size() <= 25


def test_cache_skips_content_larger_than_itself(tmp_path: Path) -> None:
    cache = OriginalCache(tmp_path, 5)
    cache.put("big", b"x" * 6)

    assert cache.get("big") is None
    assert cache.size() == 0


def test_a_zero_byte_cache_is_off(tmp_path: Path) -> None:
    cache = OriginalCache(tmp_path / "never-created", 0)
    cache.put("a", b"a")

    assert cache.get("a") is None
    assert not (tmp_path / "never-created").exists()


def test_cache_ignores_files_being_written(tmp_path: Path) -> None:
    cache = OriginalCache(tmp_path, 10)
    (tmp_path / ".tmp-partial").write_bytes(b"x" * 100)
    cache.put("a", b"a" * 5)

    assert cache.size() == 5
    assert (tmp_path / ".tmp-partial").exists()
