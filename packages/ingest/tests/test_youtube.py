"""YouTube captions to transcript pages. yt-dlp is replaced by a fake; the captions are synthetic."""

import pytest

from alexandria_ingest.pipeline import IndexedDocument
from alexandria_ingest.transcript import TranscriptExtractor, parse_transcript
from alexandria_ingest.web import WebPageError
from alexandria_ingest.youtube import (
    Captions,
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
