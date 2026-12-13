"""Pages of a stored document as images, rendered on request from the source's original file.

Alexandria stores extracted text only, so figures and charts are invisible to `get_pages`. Rather than storing
rendered pages (a second copy of the source that grows with every document), `PageImages` downloads the original
from the source when asked, renders the requested pages, and keeps recently downloaded originals in a size-capped
disk cache.
"""

import hashlib
import io
import logging
import os
import tempfile
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path, PurePosixPath

import pypdfium2 as pdfium
from PIL import Image, ImageSequence

from alexandria_core.protocols import DocumentStore, OriginalFiles

log = logging.getLogger(__name__)

LONG_SIDE = 1500  # pixels on a page's long side: small chart labels stay legible, a page stays a few hundred KB
PDF_SUFFIXES = frozenset({".pdf"})
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"})
RENDERABLE_SUFFIXES = PDF_SUFFIXES | IMAGE_SUFFIXES
_TEMP_PREFIX = ".tmp-"


class PageImageError(Exception):
    """A page can't be shown as an image; the message says why, for the agent."""


class OriginalCache:
    """Recently downloaded original files on disk, at most `max_bytes` in total; the least recently used go first.

    A disposable cache, not a copy of the library: deleting the directory only costs a download. Safe to share
    between threads and processes: files are written under a temporary name and renamed into place, and an entry
    removed by someone else is a miss.
    """

    def __init__(self, directory: Path, max_bytes: int) -> None:
        self._directory = directory
        self._max_bytes = max_bytes

    @staticmethod
    def key(source_id: str, content_hash: str) -> str:
        """The cache key of one version of a file: a changed file gets a new key and is downloaded again."""
        return hashlib.sha256(f"{source_id}\n{content_hash}".encode()).hexdigest()

    def get(self, key: str) -> bytes | None:
        """The cached content, or None. A hit counts as a use, so the entry is evicted later."""
        path = self._directory / key
        try:
            content = path.read_bytes()
            os.utime(path)
        except FileNotFoundError:
            return None
        return content

    def put(self, key: str, content: bytes) -> None:
        """Cache `content`, then evict the least recently used entries until the cache fits again.

        Content larger than the whole cache isn't cached; `max_bytes` 0 turns the cache off.
        """
        if len(content) > self._max_bytes:
            return
        self._directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self._directory, prefix=_TEMP_PREFIX, delete=False) as temporary:
            temporary.write(content)
        Path(temporary.name).replace(self._directory / key)
        self._evict(keep=key)

    def size(self) -> int:
        """Bytes in the cache."""
        return sum(size for _, size, _ in self._entries())

    def _evict(self, keep: str) -> None:
        entries = sorted(self._entries(), key=lambda entry: entry[0])
        total = sum(size for _, size, _ in entries)
        for _, size, path in entries:
            if total <= self._max_bytes:
                break
            if path.name == keep:
                continue
            with suppress(FileNotFoundError):  # another process evicted it first
                path.unlink()
            total -= size

    def _entries(self) -> Iterator[tuple[float, int, Path]]:
        """(last use, size, path) of every cached file; temporary files being written are skipped."""
        if not self._directory.is_dir():
            return
        for path in self._directory.iterdir():
            if path.name.startswith(_TEMP_PREFIX):
                continue
            with suppress(FileNotFoundError):
                stat = path.stat()
                yield stat.st_mtime, stat.st_size, path


class PageImages:
    """Renders pages of stored documents from their originals in the source.

    Before rendering, the source's current hash is compared with the one stored at ingestion, so a page image always
    belongs to the same version of the file as the text `get_pages` returns.
    """

    def __init__(
        self, store: DocumentStore, originals: OriginalFiles, cache: OriginalCache, long_side: int = LONG_SIDE
    ) -> None:
        self._store = store
        self._originals = originals
        self._cache = cache
        self._long_side = long_side

    def render(self, document_id: int, first: int, last: int) -> list[bytes]:
        """PNG images of pages `first` to `last` (1-based, inclusive) of a stored document.

        Raises:
            PageImageError: If the document doesn't exist, isn't a PDF or image, has fewer pages, or its source file
                is gone or changed since it was ingested.
        """
        document = self._store.get_document(document_id)
        if document is None:
            raise PageImageError(f"No document {document_id}.")
        suffix = PurePosixPath(document.path).suffix.lower()
        if suffix not in RENDERABLE_SUFFIXES:
            raise PageImageError(
                f"Page images are only available for PDFs and images, not {suffix or 'this'} files; use get_pages."
            )
        if last > document.page_count:
            raise PageImageError(f"Document {document_id} has {document.page_count} pages.")

        current = self._originals.current_hash(document.source_id)
        if current is None:
            raise PageImageError(f"The source file of document {document_id} no longer exists.")
        if current != document.content_hash:
            raise PageImageError(
                f"Document {document_id} changed in the source since it was ingested, so its pages may not match "
                "get_pages; it can be shown again after the next sync."
            )

        content = self._original(document.source_id, document.content_hash)
        if suffix in PDF_SUFFIXES:
            return _render_pdf(content, first, last, self._long_side)
        return _render_image(content, first, last, self._long_side)

    def _original(self, source_id: str, content_hash: str) -> bytes:
        key = OriginalCache.key(source_id, content_hash)
        content = self._cache.get(key)
        if content is None:
            log.info("Downloading %s to render its pages", source_id)
            content = self._originals.download(source_id)
            self._cache.put(key, content)
        return content


def _render_pdf(content: bytes, first: int, last: int, long_side: int) -> list[bytes]:
    pdf = pdfium.PdfDocument(content)
    try:
        if last > len(pdf):
            raise PageImageError(f"The file has {len(pdf)} pages.")
        images = []
        for index in range(first - 1, last):
            page = pdf[index]
            try:
                scale = long_side / max(page.get_size())  # sizes are in points, 72 per inch at scale 1
                images.append(_png(page.render(scale=scale).to_pil()))
            finally:
                page.close()
        return images
    finally:
        pdf.close()


def _render_image(content: bytes, first: int, last: int, long_side: int) -> list[bytes]:
    """Frames of an image file as pages: one for most formats, several for a multi-page TIFF."""
    with Image.open(io.BytesIO(content)) as image:
        frames = [frame.copy() for frame in ImageSequence.Iterator(image)]
    if last > len(frames):
        raise PageImageError(f"The file has {len(frames)} pages.")
    images = []
    for frame in frames[first - 1 : last]:
        frame.thumbnail((long_side, long_side))  # only ever shrinks
        images.append(_png(frame))
    return images


def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()
