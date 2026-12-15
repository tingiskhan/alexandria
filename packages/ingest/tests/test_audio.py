"""Audio and video to transcript pages. Recordings are synthesised here; Whisper is replaced by a fake."""

import math
import struct
import wave
from io import BytesIO

import numpy as np
import pytest

from alexandria_ingest.audio import SAMPLE_RATE, AudioExtractor, WhisperTranscriber, cues_from_chunks, decode_audio
from alexandria_ingest.extract import make_extractor
from alexandria_ingest.settings import ExtractSettings
from alexandria_ingest.transcript import Cue


def tone_wav(seconds: float, rate: int = 44_100, channels: int = 2) -> bytes:
    """A 440 Hz tone as 16-bit PCM WAV."""
    frames = int(seconds * rate)
    samples = (int(10_000 * math.sin(2 * math.pi * 440 * i / rate)) for i in range(frames))
    buffer = BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"".join(struct.pack("<h", s) * channels for s in samples))
    return buffer.getvalue()


def test_decode_resamples_to_16_khz_mono() -> None:
    audio = decode_audio(tone_wav(2.0))

    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert abs(audio.size - 2 * SAMPLE_RATE) < SAMPLE_RATE // 100
    assert 0.2 < float(np.abs(audio).max()) <= 1.0


def test_decode_refuses_what_is_not_audio() -> None:
    with pytest.raises(ValueError, match="cannot decode audio"):
        decode_audio(b"not a recording at all")


def test_chunks_become_cues_with_open_ends_closed() -> None:
    chunks = [
        {"timestamp": (0.0, 4.5), "text": " Momentum is the tendency of winners to keep winning."},
        {"timestamp": (4.5, None), "text": " Until it crashes."},
        {"timestamp": (31.0, 33.0), "text": "  "},
        {"timestamp": (None, None), "text": "Last words"},
    ]

    assert cues_from_chunks(chunks, duration=40.0) == [
        Cue(0.0, 4.5, "Momentum is the tendency of winners to keep winning."),
        Cue(4.5, 31.0, "Until it crashes."),
        Cue(33.0, 40.0, "Last words"),
    ]


def test_recording_becomes_pages_of_time_blocks() -> None:
    heard: list[int] = []

    def transcribe(audio: np.ndarray) -> list[Cue]:
        heard.append(audio.size)
        return [Cue(400.0, 405.0, "Second block."), Cue(1.0, 3.0, "Welcome to the show.")]

    pages = AudioExtractor(transcribe, block_minutes=5).extract(tone_wav(1.0), "episode.wav")

    [samples] = heard
    assert abs(samples - SAMPLE_RATE) < SAMPLE_RATE // 100
    assert [p.number for p in pages] == [1, 2]
    assert pages[0].markdown == "## [00:00:00–00:05:00]\n\nWelcome to the show."
    assert pages[1].markdown == "## [00:05:00–00:10:00]\n\nSecond block."


def test_a_recording_without_speech_fails() -> None:
    with pytest.raises(ValueError, match=r"silence\.wav: no speech transcribed"):
        AudioExtractor(lambda _: []).extract(tone_wav(0.5), "silence.wav")


def test_an_undecodable_recording_fails_with_its_name() -> None:
    with pytest.raises(ValueError, match=r"broken\.mp3: cannot decode audio"):
        AudioExtractor(lambda _: []).extract(b"junk", "broken.mp3")


def test_make_extractor_routes_audio_and_video_without_loading_a_model() -> None:
    settings = ExtractSettings(formats=frozenset({"mp3", "mp4", "vtt"}), asr_model="openai/whisper-base")

    router = make_extractor(settings)

    audio = router.extractors["mp3"]
    assert isinstance(audio, AudioExtractor)
    assert router.extractors["mp4"] is audio
    transcriber = audio._transcriber
    assert isinstance(transcriber, WhisperTranscriber)
    assert transcriber.model == "openai/whisper-base"
    assert transcriber._pipeline is None


def test_whisper_transcriber_skips_the_model_for_empty_audio() -> None:
    transcriber = WhisperTranscriber("openai/whisper-base")

    assert transcriber(np.zeros(0, dtype=np.float32)) == []
    assert transcriber._pipeline is None


def test_whisper_transcriber_passes_language_and_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []

    def fake_pipeline(inputs: dict, **kwargs: object) -> dict:
        calls.append({"sampling_rate": inputs["sampling_rate"], **kwargs})
        return {"text": "Hi", "chunks": [{"timestamp": (0.0, None), "text": " Hi"}]}

    transcriber = WhisperTranscriber("openai/whisper-base", language="en", batch_size=2)
    monkeypatch.setattr(transcriber, "_pipeline", fake_pipeline)

    assert transcriber(np.zeros(SAMPLE_RATE * 3, dtype=np.float32)) == [Cue(0.0, 3.0, "Hi")]
    assert calls == [
        {
            "sampling_rate": SAMPLE_RATE,
            "chunk_length_s": 30,
            "batch_size": 2,
            "return_timestamps": True,
            "generate_kwargs": {"task": "transcribe", "language": "en"},
        }
    ]
