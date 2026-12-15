"""Audio and video: speech to timestamped transcript pages, with Whisper.

A recording (a podcast episode, a recorded talk) is decoded with PyAV, whose wheels bundle FFmpeg, to 16 kHz mono,
transcribed by a Whisper model through Hugging Face transformers, and cut into the same pages of fixed time blocks
as a `.vtt` file (see `transcript`): page N covers minutes (N-1)*block to N*block and starts with its time range,
so a search hit cites a time. A video file is read for its audio track only.

The model loads on the first recording, so a sync that only meets documents never loads it. It runs on the GPU
when PyTorch sees one, in half precision, and else on the CPU, where a long recording takes a while: a smaller
model (ALEXANDRIA_EXTRACT_ASR_MODEL) is the lever there. Whisper does not tell speakers apart, so the pages have no
speaker names.
"""

import logging
from collections.abc import Callable, Iterable, Mapping
from io import BytesIO
from typing import Any

import av
import numpy as np

from alexandria_core.models import Page
from alexandria_ingest.transcript import Cue, Transcript, transcript_pages

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000  # what Whisper expects
CHUNK_SECONDS = 30  # Whisper's window; longer recordings are transcribed in windows of this length

type Transcriber = Callable[[np.ndarray], list[Cue]]
"""Speech to cues: 16 kHz mono float32 samples in, timed text out."""


def decode_audio(content: bytes) -> np.ndarray:
    """The first audio stream of an audio or video file, as 16 kHz mono float32 samples in [-1, 1].

    Raises:
        ValueError: if the file can't be decoded or has no audio stream.
    """
    try:
        with av.open(BytesIO(content), mode="r") as container:
            if not container.streams.audio:
                raise ValueError("no audio stream")
            resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
            parts: list[np.ndarray] = []
            for frame in container.decode(container.streams.audio[0]):
                if isinstance(frame, av.AudioFrame):
                    parts.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(frame))
            parts.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(None))
    except av.FFmpegError as error:
        raise ValueError(f"cannot decode audio: {error}") from error
    return np.concatenate(parts).astype(np.float32, copy=False) if parts else np.zeros(0, dtype=np.float32)


def cues_from_chunks(chunks: Iterable[Mapping[str, Any]], duration: float) -> list[Cue]:
    """The transformers ASR pipeline's `chunks` as Cues.

    Each chunk is `{"timestamp": (start, end), "text": ...}`. Whisper leaves the end of the last chunk open (None)
    when speech runs to the end of a window; it ends at the next chunk's start, or at `duration` for the last one.
    A missing start takes the previous chunk's end. Empty texts are dropped.
    """
    timed = []
    previous_end = 0.0
    for chunk in chunks:
        start, end = chunk.get("timestamp") or (None, None)
        start = previous_end if start is None else float(start)
        timed.append((start, None if end is None else float(end), str(chunk.get("text", "")).strip()))
        previous_end = start if end is None else float(end)
    cues = []
    for index, (start, open_end, text) in enumerate(timed):
        end = open_end
        if end is None:
            end = timed[index + 1][0] if index + 1 < len(timed) else max(duration, start)
        if text:
            cues.append(Cue(start=start, end=max(end, start), text=text))
    return cues


class WhisperTranscriber:
    """A Transcriber running a Whisper checkpoint from the Hugging Face Hub, loaded on first use."""

    def __init__(self, model: str, *, language: str | None = None, batch_size: int = 8) -> None:
        self.model = model
        self.language = language
        self.batch_size = batch_size
        self._pipeline: Any = None

    def __call__(self, audio: np.ndarray) -> list[Cue]:
        """Transcribe in 30-second windows, batched, with segment timestamps."""
        if audio.size == 0:
            return []
        generate_kwargs: dict[str, Any] = {"task": "transcribe"}
        if self.language:
            generate_kwargs["language"] = self.language
        result = self._load()(
            {"raw": audio, "sampling_rate": SAMPLE_RATE},
            chunk_length_s=CHUNK_SECONDS,
            batch_size=self.batch_size,
            return_timestamps=True,
            generate_kwargs=generate_kwargs,
        )
        return cues_from_chunks(result.get("chunks", []), duration=audio.size / SAMPLE_RATE)

    def _load(self) -> Any:
        """The transformers pipeline (untyped), loaded on the first call."""
        if self._pipeline is None:
            # Imported here: heavy, and only needed once a recording turns up.
            import torch  # noqa: PLC0415
            from transformers import pipeline  # noqa: PLC0415

            gpu = torch.cuda.is_available()
            log.info("Loading %s for speech recognition on the %s", self.model, "GPU" if gpu else "CPU")
            self._pipeline = pipeline(
                "automatic-speech-recognition",
                model=self.model,
                device="cuda:0" if gpu else "cpu",
                dtype=torch.float16 if gpu else torch.float32,
            )
        return self._pipeline


class AudioExtractor:
    """An Extractor for audio and video files: transcribe, then one page per `block_minutes` block of time.

    Raises ValueError for a file that can't be decoded or in which nothing was transcribed, so it is recorded as
    failed rather than stored empty.
    """

    def __init__(self, transcriber: Transcriber, block_minutes: int = 5) -> None:
        if block_minutes <= 0:
            raise ValueError("block_minutes must be positive")
        self._transcriber = transcriber
        self._block_seconds = block_minutes * 60

    def extract(self, content: bytes, name: str) -> list[Page]:
        """Decode, transcribe and cut into pages of fixed time blocks."""
        try:
            audio = decode_audio(content)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
        log.info("Transcribing %s (%.0f minutes)", name, audio.size / SAMPLE_RATE / 60)
        cues = self._transcriber(audio)
        if not cues:
            raise ValueError(f"{name}: no speech transcribed")
        return transcript_pages(Transcript(cues=tuple(sorted(cues, key=lambda c: c.start))), self._block_seconds)
