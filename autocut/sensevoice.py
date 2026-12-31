import random
from contextlib import contextmanager

import numpy as np

from .backend import TranscriptionBackend, timed_subtitles
from .type import LANG


@contextmanager
def _preserve_state():
    # Model construction seeds all three generators, including on failure.
    import torch

    py_state = random.getstate()
    np_state = np.random.get_state()
    threads = torch.get_num_threads()
    # Avoid waking up CUDA for a CPU transcription.
    devices = (
        list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    )
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        if torch.get_num_threads() != threads:
            torch.set_num_threads(threads)


class SenseVoiceModel(TranscriptionBackend):
    """Local SenseVoiceSmall with timestamps from FunASR's FSMN VAD."""

    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate
        self.model = None

    def load(self, device=None, vad=True):
        if not vad:
            raise ValueError("SenseVoice needs VAD to time cuts. Omit --vad 0.")
        with _preserve_state():
            try:
                from funasr import AutoModel
            except ImportError as exc:
                raise ImportError(
                    "Install SenseVoice with: pip install '.[sensevoice]'"
                ) from exc

            self.model = AutoModel(
                model="iic/SenseVoiceSmall",
                vad_model="fsmn-vad",
                vad_kwargs={"max_single_segment_time": 15000},
                device=device or "cpu",
                disable_update=True,
            )

    @staticmethod
    def check_language(lang, prompt):
        if prompt:
            raise ValueError("SenseVoice does not support --prompt.")
        language = {"Japanese": "ja", "Korean": "ko"}.get(lang, lang)
        if language not in ("auto", "zh", "en", "ja", "ko", "yue"):
            raise ValueError("SenseVoice supports auto, zh, en, ja, ko and yue.")
        return language

    def transcribe(self, audio, speech_array_indices, lang: LANG, prompt=""):
        language = self.check_language(lang, prompt)
        # FunASR accepts channels first. Use the same sample axis for the
        # input, the origin timestamp and the final subtitle duration.
        audio = np.asarray(audio)
        if audio.ndim == 2 and audio.shape[0] in (1, 2):
            audio = audio.mean(axis=0, dtype=np.float32)
        if audio.ndim != 1:
            raise ValueError(
                "Expected mono (samples,) or channels-first (1 or 2, samples) audio."
            )
        if not len(audio):
            return []
        segments = self._transcribe(audio, language)
        return [
            {"origin_timestamp": {"start": 0, "end": len(audio)}, "segments": segments}
        ]

    def _transcribe(self, audio, language):
        results = self.model.generate(
            input=audio, language=language, use_itn=True, sentence_timestamp="vad"
        )
        segments = []
        duration = len(audio) / self.sample_rate
        for result in results:
            if result.get("text") and "sentence_info" not in result:
                raise RuntimeError("Missing VAD timestamps. Install funasr>=1.5.")
            for sentence in result.get("sentence_info", []):
                start = max(0, sentence["start"] / 1000)
                end = min(duration, sentence["end"] / 1000)
                text = sentence["text"].strip()
                if text and start < end:
                    segments.append({"start": start, "end": end, "text": text})
        return segments

    def gen_srt(self, transcribe_results):
        # SenseVoice also emits Japanese, which must not be simplified as Chinese.
        return timed_subtitles(transcribe_results)
