"""YouTube videos added by URL: the video's captions, indexed as a transcript.

`add-url` with a YouTube link (youtube.com/watch?v=…, youtu.be/…, /shorts/, /live/, /embed/) fetches the video's
captions with yt-dlp instead of the page, and indexes them like a `.vtt` file: pages of fixed time blocks, each
starting with its time range, so a search hit cites a time. Nothing is downloaded but the captions and the video's
metadata, and no speech recognition runs.

Captions written by the uploader are preferred over YouTube's automatic ones. Automatic captions only count in the
video's own language: YouTube offers machine translations of them into every language, which are not what was
said. Automatic captions roll (each cue repeats the line before it, with a 10 ms cue between), so repeated lines
are dropped before parsing.

The document's `source_id` is `https://www.youtube.com/watch?v=<id>` whatever form of link was added, its path
`/web/youtube.com/<id>`, its type `transcript`, its title the video's, its author the channel and its year the
upload year. yt-dlp needs a JavaScript runtime for YouTube; the `deno` package provides one.

With `transcribe` (`add-url --transcribe`), or when the video has no usable captions, the video's audio track is
downloaded instead (audio only, about 1 MB a minute, into a temporary folder) and transcribed with Whisper, as an
audio file from the source would be. YouTube's automatic captions are unpunctuated and often wrong; Whisper's text
reads far better. Either way the document has the same `source_id`, path and metadata, so one replaces the other.
"""

import hashlib
import logging
import re
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from alexandria_core.models import Document, DocumentMetadata, Page
from alexandria_core.protocols import DocumentStore, Embedder, Extractor
from alexandria_ingest.audio import SAMPLE_RATE, Transcriber, decode_audio
from alexandria_ingest.boilerplate import BoilerplateRules
from alexandria_ingest.pipeline import IndexedDocument, index_document
from alexandria_ingest.transcript import Transcript, plain_text, transcript_pages
from alexandria_ingest.web import WebPageError

log = logging.getLogger(__name__)

_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
_HOSTS = {"youtube.com", "m.youtube.com", "music.youtube.com", "youtube-nocookie.com"}
_PATH_PREFIXES = ("shorts", "live", "embed", "v")
_TIMING = re.compile(r"-->")


@dataclass(frozen=True)
class Captions:
    """A video's metadata (yt-dlp's info dict) and one caption track as WebVTT."""

    info: Mapping[str, Any]
    language: str  # the track's key, e.g. "en", "en-GB" or "en-orig"
    automatic: bool  # YouTube's speech recognition rather than the uploader's captions
    vtt: str


type CaptionFetcher = Callable[[str, str], Captions]
"""(video URL, language code) → the video's captions in that language."""


@dataclass(frozen=True)
class Recording:
    """A video's metadata (yt-dlp's info dict) and its audio track, as downloaded (m4a, webm…)."""

    info: Mapping[str, Any]
    audio: bytes


type AudioFetcher = Callable[[str], Recording]
"""Video URL → the video's audio track."""


class NoCaptionsError(WebPageError):
    """The video has no captions in the language asked for."""


def youtube_video_id(url: str) -> str | None:
    """The video id of a YouTube video link, or None if `url` isn't one."""
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https"):
        return None
    host = parts.netloc.lower().split(":")[0].removeprefix("www.")
    segments = [s for s in parts.path.split("/") if s]
    candidate = None
    if host == "youtu.be" and segments:
        candidate = segments[0]
    elif host in _HOSTS:
        if segments == ["watch"]:
            candidate = (parse_qs(parts.query).get("v") or [None])[0]
        elif len(segments) >= 2 and segments[0] in _PATH_PREFIXES:
            candidate = segments[1]
    return candidate if candidate and _VIDEO_ID.match(candidate) else None


def youtube_url(video_id: str) -> str:
    """The canonical URL of a video: its `source_id`."""
    return f"https://www.youtube.com/watch?v={video_id}"


def youtube_path(video_id: str) -> str:
    """The document path of a video: `/web/youtube.com/<id>`."""
    return f"/web/youtube.com/{video_id}"


def pick_captions(info: Mapping[str, Any], language: str) -> tuple[str, bool] | None:
    """The caption track to use for `language` ("en"): its key and whether it is automatic, or None if none fits.

    The uploader's captions in `language` or a regional variant ("en-GB") come first. Then YouTube's automatic
    captions, but only in the video's own language: "en-orig" (the original speech), else "en" when the video is
    in English or doesn't say.
    """
    language = language.lower()

    def fits(key: str) -> bool:
        return key.lower() == language or key.lower().startswith(f"{language}-")

    manual = [k for k, tracks in (info.get("subtitles") or {}).items() if tracks and fits(k) and k != "live_chat"]
    if manual:
        return min(manual, key=lambda k: (k.lower() != language, len(k))), False
    automatic = {k.lower(): k for k, tracks in (info.get("automatic_captions") or {}).items() if tracks}
    if f"{language}-orig" in automatic:
        return automatic[f"{language}-orig"], True
    spoken = str(info.get("language") or "").lower()
    if language in automatic and (not spoken or spoken == language or spoken.startswith(f"{language}-")):
        return automatic[language], True
    return None


def drop_rolling_lines(vtt: str) -> str:
    """Automatic captions without their repeats.

    In each cue, blank lines and lines whose text equals the last line kept are dropped, and so are cues left
    without text. Cues are split on empty lines only: YouTube puts a line holding a single space right below the
    timing line, which a looser split would take for the end of the cue.
    """
    blocks = re.split(r"\n\n+", vtt.replace("\r\n", "\n"))
    kept: list[str] = []
    last = None
    for block in blocks:
        lines = block.split("\n")
        timing = next((i for i, line in enumerate(lines) if _TIMING.search(line)), None)
        if timing is None:
            kept.append(block)
            continue
        text = []
        for line in lines[timing + 1 :]:
            plain = plain_text(line)
            if plain and plain != last:
                text.append(line)
                last = plain
        if text:
            kept.append("\n".join([*lines[: timing + 1], *text]))
    return "\n\n".join(kept) + "\n"


def with_title(vtt: str, title: str) -> str:
    """The WebVTT with `title` in its header (`WEBVTT - title`), which TranscriptExtractor puts above page 1."""
    title = " ".join(title.split())
    lines = vtt.removeprefix("﻿").split("\n", 1)
    rest = lines[1] if len(lines) > 1 else ""
    if not lines[0].strip().startswith("WEBVTT"):
        rest = vtt.removeprefix("﻿")
    return f"WEBVTT - {title}\n{rest}" if title else f"WEBVTT\n{rest}"


def video_metadata(info: Mapping[str, Any], video_id: str) -> DocumentMetadata:
    """Title, channel as author and upload year, from yt-dlp's info dict."""
    author = info.get("channel") or info.get("uploader")
    upload_date = str(info.get("upload_date") or "")
    return DocumentMetadata(
        title=" ".join(str(info.get("title") or "").split()) or video_id,
        authors=(str(author).strip(),) if author and str(author).strip() else (),
        year=int(upload_date[:4]) if re.match(r"^\d{4}", upload_date) else None,
        doc_type="transcript",
    )


def fetch_captions(url: str, language: str) -> Captions:
    """Fetch a video's metadata and its captions in `language` with yt-dlp (see `pick_captions`).

    Raises:
        NoCaptionsError: if the video has no captions in `language`.
        WebPageError: if yt-dlp can't read the video.
    """
    # Imported here: only needed for YouTube links.
    from yt_dlp import YoutubeDL  # noqa: PLC0415
    from yt_dlp.utils import YoutubeDLError  # noqa: PLC0415

    # Only captions are wanted, so a video whose formats yt-dlp cannot list is no error.
    options: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "skip_download": True,
        "ignore_no_formats_error": True,
    }
    try:
        with YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=False)
        if not isinstance(info, dict):
            raise WebPageError(f"{url}: not a video")
        picked = pick_captions(info, language)
        if picked is None:
            raise NoCaptionsError(f"{url}: the video has no {language!r} captions")
        key, automatic = picked
        with tempfile.TemporaryDirectory() as directory:
            subtitles = {
                **options,
                "writesubtitles": not automatic,
                "writeautomaticsub": automatic,
                "subtitleslangs": [key],
                "subtitlesformat": "vtt",
                "outtmpl": {"default": str(Path(directory) / "%(id)s.%(ext)s")},
            }
            with YoutubeDL(subtitles) as ydl:
                ydl.process_ie_result(info, download=True)
            files = sorted(Path(directory).glob("*.vtt"))
            if not files:
                raise WebPageError(f"{url}: yt-dlp wrote no {key!r} captions")
            vtt = files[0].read_text(encoding="utf-8-sig")
    except YoutubeDLError as error:
        raise WebPageError(f"{url}: {error}") from error
    return Captions(info=info, language=key, automatic=automatic, vtt=vtt)


def fetch_audio(url: str) -> Recording:
    """Download a video's metadata and its best audio-only track with yt-dlp; nothing is re-encoded.

    Raises:
        WebPageError: if yt-dlp can't read or download the video.
    """
    from yt_dlp import YoutubeDL  # noqa: PLC0415
    from yt_dlp.utils import YoutubeDLError  # noqa: PLC0415

    try:
        with tempfile.TemporaryDirectory() as directory:
            options: dict[str, Any] = {
                "quiet": True,
                "no_warnings": True,
                "noplaylist": True,
                "format": "bestaudio/best",  # audio only when YouTube offers it, which it does for nearly every video
                "outtmpl": {"default": str(Path(directory) / "%(id)s.%(ext)s")},
            }
            with YoutubeDL(options) as ydl:
                info = ydl.extract_info(url, download=True)
            if not isinstance(info, dict):
                raise WebPageError(f"{url}: not a video")
            files = sorted(p for p in Path(directory).iterdir() if p.is_file() and not p.name.endswith(".part"))
            if not files:
                raise WebPageError(f"{url}: yt-dlp downloaded no audio")
            audio = files[0].read_bytes()
    except YoutubeDLError as error:
        raise WebPageError(f"{url}: {error}") from error
    return Recording(info=info, audio=audio)


def transcribe_recording(recording: Recording, transcriber: Transcriber, title: str, block_minutes: int) -> list[Page]:
    """Decode the audio, transcribe it and cut it into pages of `block_minutes`, with `title` above page 1.

    Raises:
        WebPageError: if the audio can't be decoded or nothing was transcribed.
    """
    try:
        audio = decode_audio(recording.audio)
    except ValueError as error:
        raise WebPageError(f"{title}: {error}") from error
    log.info("Transcribing %s (%.0f minutes)", title, audio.size / SAMPLE_RATE / 60)
    cues = transcriber(audio)
    if not cues:
        raise WebPageError(f"{title}: no speech transcribed")
    transcript = Transcript(cues=tuple(sorted(cues, key=lambda c: c.start)), title=title or None)
    return transcript_pages(transcript, block_minutes * 60)


def prepare_youtube_video(
    url: str,
    *,
    extractor: Extractor,
    embedder: Embedder,
    store: DocumentStore,
    max_tokens: int,
    language: str = "en",
    transcribe: bool = False,
    transcriber: Transcriber | None = None,
    block_minutes: int = 5,
    fetch: CaptionFetcher = fetch_captions,
    fetch_recording: AudioFetcher = fetch_audio,
    boilerplate: BoilerplateRules | None = None,
) -> IndexedDocument | None:
    """Captions or Whisper → transcript pages → chunk → embed. Writes nothing. None when the stored copy is current.

    Captions unless `transcribe`; a video without captions in `language` is transcribed instead, when there is a
    `transcriber`. `extractor` must read `.vtt` (the default ALEXANDRIA_EXTRACT_FORMATS do).

    Raises:
        WebPageError: if `url` isn't a YouTube video, or neither captions nor audio can be fetched and read.
    """
    video_id = youtube_video_id(url)
    if video_id is None:
        raise WebPageError(f"Not a YouTube video link: {url!r}")
    source_id = youtube_url(video_id)
    if transcribe and transcriber is None:
        raise WebPageError(f"{source_id}: transcription needs a Whisper transcriber")
    if not transcribe:
        try:
            return _from_captions(
                fetch(source_id, language),
                video_id,
                extractor=extractor,
                store=store,
                embedder=embedder,
                max_tokens=max_tokens,
                boilerplate=boilerplate,
            )
        except NoCaptionsError:
            if transcriber is None:
                raise
            log.info("%s: no %r captions; transcribing the audio instead", source_id, language)
    if transcriber is None:  # unreachable: checked above; narrows the type
        raise WebPageError(f"{source_id}: no transcriber")
    recording = fetch_recording(source_id)
    content_hash = hashlib.sha256(b"whisper\0" + recording.audio).hexdigest()
    if store.content_hash(source_id) == content_hash:
        return None
    metadata = video_metadata(recording.info, video_id)
    pages = transcribe_recording(recording, transcriber, metadata.title, block_minutes)
    document = Document(
        source_id=source_id,
        path=youtube_path(video_id),
        metadata=metadata,
        content_hash=content_hash,
        pages=tuple(pages),
    )
    return index_document(document, embedder=embedder, store=store, max_tokens=max_tokens, boilerplate=boilerplate)


def _from_captions(
    captions: Captions,
    video_id: str,
    *,
    extractor: Extractor,
    store: DocumentStore,
    embedder: Embedder,
    max_tokens: int,
    boilerplate: BoilerplateRules | None,
) -> IndexedDocument | None:
    """The captions path of `prepare_youtube_video`."""
    source_id = youtube_url(video_id)
    metadata = video_metadata(captions.info, video_id)
    vtt = drop_rolling_lines(captions.vtt) if captions.automatic else captions.vtt
    content = with_title(vtt, metadata.title).encode()
    content_hash = hashlib.sha256(content).hexdigest()
    if store.content_hash(source_id) == content_hash:
        return None
    log.info("%s: %s captions %r", source_id, "automatic" if captions.automatic else "uploaded", captions.language)
    pages = extractor.extract(content, f"{video_id}.vtt")
    document = Document(
        source_id=source_id,
        path=youtube_path(video_id),
        metadata=metadata,
        content_hash=content_hash,
        pages=tuple(pages),
    )
    return index_document(document, embedder=embedder, store=store, max_tokens=max_tokens, boilerplate=boilerplate)
