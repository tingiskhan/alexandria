"""YouTube captions to transcript pages. yt-dlp is replaced by a fake; the captions are synthetic."""

import math
import struct
import wave
from io import BytesIO

import numpy as np
import pytest

from alexandria_ingest.audio import SAMPLE_RATE
from alexandria_ingest.pipeline import IndexedDocument
from alexandria_ingest.transcript import Cue, TranscriptExtractor, parse_transcript
from alexandria_ingest.web import WebPageError
from alexandria_ingest.youtube import (
    Captions,
    NoCaptionsError,
    Recording,
    drop_rolling_lines,
    pick_captions,
    prepare_youtube_video,
    video_metadata,
    with_title,
    youtube_path,
    youtube_url,
    youtube_video_id,
)

from .fakes import FakeEmbedder, InMemoryStore

VIDEO = "dQw4w9WgXcQ"

# Shaped like YouTube's automatic captions: each cue repeats the line before, with a 10 ms cue in between.
ROLLING = """WEBVTT
Kind: captions
Language: en

00:00:00.080 --> 00:00:02.150 align:start position:0%
·
momentum<00:00:00.640><c> is</c><00:00:00.960><c> the</c><00:00:01.200><c> tendency</c>

00:00:02.150 --> 00:00:02.160 align:start position:0%
momentum is the tendency
·

00:00:02.160 --> 00:00:04.550 align:start position:0%
momentum is the tendency
of<00:00:02.560><c> winners</c><00:00:02.800><c> to</c><00:00:03.000><c> keep</c><00:00:03.300><c> winning</c>

00:00:04.550 --> 00:00:04.560 align:start position:0%
of winners to keep winning
·

00:05:01.000 --> 00:05:03.000 align:start position:0%
of winners to keep winning
until<00:05:01.500><c> it</c><00:05:02.000><c> crashes</c>
""".replace("·", " ")  # YouTube writes a line holding one space

INFO = {
    "id": VIDEO,
    "title": "Momentum  crashes\nexplained",
    "channel": "Factor Talks",
    "upload_date": "20210314",
    "language": "en",
}


@pytest.mark.parametrize(
    "url",
    [
        f"https://www.youtube.com/watch?v={VIDEO}",
        f"https://youtube.com/watch?v={VIDEO}&t=42s&list=PL1",
        f"https://m.youtube.com/watch?v={VIDEO}",
        f"https://youtu.be/{VIDEO}?si=abc",
        f"https://www.youtube.com/shorts/{VIDEO}",
        f"https://www.youtube.com/live/{VIDEO}",
        f"https://www.youtube-nocookie.com/embed/{VIDEO}",
    ],
)
def test_video_links_give_the_video_id(url: str) -> None:
    assert youtube_video_id(url) == VIDEO


@pytest.mark.parametrize(
    "url",
    [
        "https://example.org/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com/@factortalks",
        "https://www.youtube.com/watch?v=short",
        "https://www.youtube.com/playlist?list=PL1",
        f"ftp://youtu.be/{VIDEO}",
    ],
)
def test_other_links_are_not_videos(url: str) -> None:
    assert youtube_video_id(url) is None


def test_canonical_url_and_path() -> None:
    assert youtube_url(VIDEO) == f"https://www.youtube.com/watch?v={VIDEO}"
    assert youtube_path(VIDEO) == f"/web/youtube.com/{VIDEO}"


def track() -> list[dict]:
    return [{"ext": "vtt", "url": "https://example.invalid/captions"}]


@pytest.mark.parametrize(
    ("info", "picked"),
    [
        ({"subtitles": {"en-GB": track(), "en": track(), "sv": track()}}, ("en", False)),
        ({"subtitles": {"en-US": track()}, "automatic_captions": {"en-orig": track()}}, ("en-US", False)),
        ({"subtitles": {"sv": track()}, "automatic_captions": {"en-orig": track(), "en": track()}}, ("en-orig", True)),
        ({"automatic_captions": {"en": track()}, "language": "en-US"}, ("en", True)),
        ({"automatic_captions": {"en": track()}}, ("en", True)),
        ({"automatic_captions": {"en": track(), "sv-orig": track()}, "language": "sv"}, None),  # a translation
        ({"subtitles": {"live_chat": track()}, "automatic_captions": {}}, None),
        ({"subtitles": {"en": []}}, None),
    ],
)
def test_pick_captions_prefers_the_uploaders_and_never_takes_a_translation(
    info: dict, picked: tuple[str, bool] | None
) -> None:
    assert pick_captions(info, "en") == picked


def test_rolling_captions_keep_each_line_once() -> None:
    cues = parse_transcript(drop_rolling_lines(ROLLING)).cues

    assert [(c.start, c.text) for c in cues] == [
        (0.08, "momentum is the tendency"),
        (2.16, "of winners to keep winning"),
        (301.0, "until it crashes"),
    ]


def test_with_title_names_the_video_in_the_header() -> None:
    assert with_title("WEBVTT\nKind: captions\n\n00:01.000 --> 00:02.000\nx", " A  talk ").startswith(
        "WEBVTT - A talk\nKind: captions\n"
    )
    assert with_title("00:01.000 --> 00:02.000\nx", "") == "WEBVTT\n00:01.000 --> 00:02.000\nx"


def test_video_metadata() -> None:
    metadata = video_metadata(INFO, VIDEO)

    assert (metadata.title, metadata.authors, metadata.year, metadata.doc_type) == (
        "Momentum crashes explained",
        ("Factor Talks",),
        2021,
        "transcript",
    )
    assert video_metadata({"uploader": " Someone "}, VIDEO).title == VIDEO
    assert video_metadata({"uploader": " Someone "}, VIDEO).authors == ("Someone",)


def test_prepare_youtube_video_indexes_captions_and_skips_unchanged_ones() -> None:
    store = InMemoryStore()
    requested: list[tuple[str, str]] = []

    def fetch(url: str, language: str) -> Captions:
        requested.append((url, language))
        return Captions(info=INFO, language="en", automatic=True, vtt=ROLLING)

    def prepare() -> IndexedDocument | None:
        return prepare_youtube_video(
            f"https://youtu.be/{VIDEO}?t=10",
            extractor=TranscriptExtractor(),
            embedder=FakeEmbedder(),
            store=store,
            max_tokens=500,
            fetch=fetch,
        )

    indexed = prepare()

    assert isinstance(indexed, IndexedDocument)
    assert requested == [(youtube_url(VIDEO), "en")]
    document = indexed.document
    assert (document.source_id, document.path) == (youtube_url(VIDEO), youtube_path(VIDEO))
    assert document.metadata.doc_type == "transcript"
    assert [p.number for p in document.pages] == [1, 2]
    assert document.pages[0].markdown == (
        "# Momentum crashes explained\n\n## [00:00:00–00:05:00]\n\nmomentum is the tendency of winners to keep winning"
    )
    assert document.pages[1].markdown == "## [00:05:00–00:10:00]\n\nuntil it crashes"
    assert indexed.chunks

    store.upsert_document(document, list(indexed.chunks))
    assert prepare() is None


def test_prepare_youtube_video_refuses_other_links() -> None:
    with pytest.raises(WebPageError, match="Not a YouTube video link"):
        prepare_youtube_video(
            "https://example.org/talk",
            extractor=TranscriptExtractor(),
            embedder=FakeEmbedder(),
            store=InMemoryStore(),
            max_tokens=500,
            fetch=lambda url, language: pytest.fail("fetched"),
        )


def tone_wav(seconds: float) -> bytes:
    """Silence-free audio PyAV can decode: a 440 Hz tone as 16 kHz mono WAV."""
    rate = 16_000
    buffer = BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(i / 6))) for i in range(int(seconds * rate))))
    return buffer.getvalue()


class FakeYouTube:
    """Captions, audio and a transcriber, recording what was asked of each."""

    def __init__(self, captions: Captions | None = None, audio: bytes | None = None) -> None:
        self.captions, self.audio = captions, audio if audio is not None else tone_wav(1.0)
        self.calls: list[str] = []

    def fetch(self, url: str, language: str) -> Captions:
        self.calls.append("captions")
        if self.captions is None:
            raise NoCaptionsError(f"{url}: the video has no {language!r} captions")
        return self.captions

    def fetch_recording(self, url: str) -> Recording:
        self.calls.append("audio")
        return Recording(info=INFO, audio=self.audio)

    def transcribe(self, audio: np.ndarray) -> list[Cue]:
        self.calls.append(f"whisper {audio.size / SAMPLE_RATE:.0f}s")
        return [
            Cue(2.0, 5.0, "Momentum is the tendency of winners to keep winning."),
            Cue(320.0, 324.0, "Until it crashes."),
        ]

    def prepare(
        self, store: InMemoryStore, *, transcribe: bool, with_transcriber: bool = True
    ) -> IndexedDocument | None:
        return prepare_youtube_video(
            f"https://youtu.be/{VIDEO}",
            extractor=TranscriptExtractor(),
            embedder=FakeEmbedder(),
            store=store,
            max_tokens=500,
            transcribe=transcribe,
            transcriber=self.transcribe if with_transcriber else None,
            fetch=self.fetch,
            fetch_recording=self.fetch_recording,
        )


def test_transcribe_downloads_the_audio_and_runs_whisper_instead_of_captions() -> None:
    youtube, store = (
        FakeYouTube(captions=Captions(info=INFO, language="en", automatic=True, vtt=ROLLING)),
        InMemoryStore(),
    )

    indexed = youtube.prepare(store, transcribe=True)

    assert youtube.calls == ["audio", "whisper 1s"]
    assert isinstance(indexed, IndexedDocument)
    document = indexed.document
    assert (document.source_id, document.path, document.metadata.title) == (
        youtube_url(VIDEO),
        youtube_path(VIDEO),
        "Momentum crashes explained",
    )
    assert [p.markdown for p in document.pages] == [
        "# Momentum crashes explained\n\n## [00:00:00–00:05:00]\n\n"
        "Momentum is the tendency of winners to keep winning.",
        "## [00:05:00–00:10:00]\n\nUntil it crashes.",
    ]


def test_the_same_audio_is_not_transcribed_twice() -> None:
    youtube, store = FakeYouTube(), InMemoryStore()
    indexed = youtube.prepare(store, transcribe=True)
    assert indexed is not None
    store.upsert_document(indexed.document, list(indexed.chunks))

    assert youtube.prepare(store, transcribe=True) is None
    assert youtube.calls == ["audio", "whisper 1s", "audio"]


def test_a_transcript_replaces_stored_captions_of_the_same_video() -> None:
    captions = Captions(info=INFO, language="en", automatic=True, vtt=ROLLING)
    youtube, store = FakeYouTube(captions=captions), InMemoryStore()
    first = youtube.prepare(store, transcribe=False)
    assert first is not None
    store.upsert_document(first.document, list(first.chunks))

    second = youtube.prepare(store, transcribe=True)

    assert second is not None
    assert second.document.source_id == first.document.source_id
    assert second.document.content_hash != first.document.content_hash


def test_a_video_without_captions_is_transcribed() -> None:
    youtube = FakeYouTube(captions=None)

    indexed = youtube.prepare(InMemoryStore(), transcribe=False)

    assert youtube.calls == ["captions", "audio", "whisper 1s"]
    assert indexed is not None


def test_without_a_transcriber_missing_captions_still_fail() -> None:
    youtube = FakeYouTube(captions=None)

    with pytest.raises(NoCaptionsError, match="no 'en' captions"):
        youtube.prepare(InMemoryStore(), transcribe=False, with_transcriber=False)
    with pytest.raises(WebPageError, match="needs a Whisper transcriber"):
        youtube.prepare(InMemoryStore(), transcribe=True, with_transcriber=False)


def test_audio_that_cannot_be_decoded_fails_the_run() -> None:
    youtube = FakeYouTube(audio=b"not audio")

    with pytest.raises(WebPageError, match="cannot decode audio"):
        youtube.prepare(InMemoryStore(), transcribe=True)
    assert youtube.calls == ["audio"]
