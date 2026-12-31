"""Transcription operations shared by the CLI and Python API."""

import datetime
from abc import ABC, abstractmethod

import srt

from .type import WhisperMode


class TranscriptionBackend(ABC):
    @abstractmethod
    def load(self, *args, **kwargs):
        """Initialize the selected model once."""

    @abstractmethod
    def transcribe(self, *args, **kwargs):
        """Run inference with the backend's input and timing settings."""

    @abstractmethod
    def gen_srt(self, transcribe_results):
        """Convert backend-specific results to timed srt.Subtitle entries."""


ASR_BACKENDS = (*WhisperMode.get_values(), "sensevoice")


def select_backend(asr_backend=None, whisper_mode=None):
    if asr_backend is not None and whisper_mode is not None:
        raise ValueError("Choose either asr_backend or whisper_mode.")
    if whisper_mode is not None:
        if whisper_mode not in WhisperMode.get_values():
            raise ValueError("Use asr_backend to select a non-Whisper backend.")
        return whisper_mode
    if asr_backend is None:
        return WhisperMode.WHISPER.value
    if asr_backend not in ASR_BACKENDS:
        raise ValueError(f"Unknown ASR backend: {asr_backend}")
    return asr_backend


def load_backend(
    name, *, sample_rate, device, vad, whisper_size, openai_rpm=None
) -> TranscriptionBackend:
    if name == "sensevoice":
        from .sensevoice import SenseVoiceModel

        model = SenseVoiceModel(sample_rate)
        model.load(device=device, vad=vad)
        return model

    from . import whisper_model

    if name == WhisperMode.OPENAI.value:
        if openai_rpm is None:
            raise ValueError("The OpenAI backend requires a file via the CLI.")
        model = whisper_model.OpenAIModel(openai_rpm, sample_rate)
        model.load()
        return model

    implementations = {
        WhisperMode.WHISPER.value: whisper_model.WhisperModel,
        WhisperMode.FASTER.value: whisper_model.FasterWhisperModel,
        WhisperMode.MLX.value: whisper_model.MLXWhisperModel,
    }
    model = implementations[name](sample_rate)
    model.load(whisper_size, device)
    return model


def timed_subtitles(transcribe_results, convert=None):
    subs = []
    prev_end = 0.0

    def _add_sub(start, end, text):
        subs.append(
            srt.Subtitle(
                index=0,
                start=datetime.timedelta(seconds=start),
                end=datetime.timedelta(seconds=end),
                content=convert(text.strip()) if convert else text.strip(),
            )
        )

    for result in transcribe_results:
        for segment in result.get("segments", []):
            start = float(segment["start"])
            end = float(segment["end"])
            if start > end:
                continue
            if start > prev_end + 1.0:
                _add_sub(prev_end, start, "< No Speech >")
            _add_sub(start, end, segment.get("text", ""))
            prev_end = end

    return subs
