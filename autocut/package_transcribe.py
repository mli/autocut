import logging
import time
from typing import List, Any, Union, Literal

import numpy as np

from . import utils
from .backend import load_backend, select_backend
from .type import WhisperMode, SPEECH_ARRAY_INDEX, WhisperModel, LANG


class Transcribe:
    def __init__(
        self,
        whisper_mode: Union[str, None] = None,
        whisper_model_size: WhisperModel.get_values() = "small",
        vad: bool = True,
        device: Union[Literal["cpu", "cuda"], None] = None,
        *,
        asr_backend: Union[str, None] = None,
    ):
        self.asr_backend = select_backend(asr_backend, whisper_mode)
        self.whisper_mode = (
            self.asr_backend if self.asr_backend in WhisperMode.get_values() else None
        )
        self.whisper_model_size = whisper_model_size
        self.vad = vad
        self.device = device
        self.sampling_rate = 16000
        self.vad_model = None
        self.detect_speech = None

        tic = time.time()
        self.backend = load_backend(
            self.asr_backend,
            sample_rate=self.sampling_rate,
            device=device,
            vad=vad,
            whisper_size=whisper_model_size,
        )
        # Existing Whisper callers may access the loaded wrapper directly.
        self.whisper_model = self.backend if self.asr_backend != "sensevoice" else None
        logging.info(f"Done Init model in {time.time() - tic:.1f} sec")

    def run(self, audio: np.ndarray, lang: LANG, prompt: str = ""):
        if self.asr_backend in (WhisperMode.MLX.value, "sensevoice"):
            # Both backends provide their own timestamps without Silero VAD.
            return self._transcribe(audio, [], lang, prompt)

        speech_array_indices = self._detect_voice_activity(audio)
        transcribe_results = self._transcribe(audio, speech_array_indices, lang, prompt)
        return transcribe_results

    def format_results_to_srt(self, transcribe_results: List[Any]):
        return self.backend.gen_srt(transcribe_results)

    def _detect_voice_activity(self, audio) -> List[SPEECH_ARRAY_INDEX]:
        """Detect segments that have voice activities"""
        if self.vad is False:
            return [{"start": 0, "end": len(audio)}]

        tic = time.time()
        if self.vad_model is None or self.detect_speech is None:
            import torch

            # torch load limit https://github.com/pytorch/vision/issues/4156
            torch.hub._validate_not_a_forked_repo = lambda a, b, c: True
            self.vad_model, funcs = torch.hub.load(
                repo_or_dir="snakers4/silero-vad", model="silero_vad", trust_repo=True
            )

            self.detect_speech = funcs[0]

        speeches = self.detect_speech(
            audio, self.vad_model, sampling_rate=self.sampling_rate
        )

        # Remove too short segments
        speeches = utils.remove_short_segments(speeches, 1.0 * self.sampling_rate)

        # Expand to avoid to tight cut. You can tune the pad length
        speeches = utils.expand_segments(
            speeches, 0.2 * self.sampling_rate, 0.0 * self.sampling_rate, audio.shape[0]
        )

        # Merge very closed segments
        speeches = utils.merge_adjacent_segments(speeches, 0.5 * self.sampling_rate)

        logging.info(f"Done voice activity detection in {time.time() - tic:.1f} sec")
        return speeches if len(speeches) > 1 else [{"start": 0, "end": len(audio)}]

    def _transcribe(
        self,
        audio: np.ndarray,
        speech_array_indices: List[SPEECH_ARRAY_INDEX],
        lang: LANG,
        prompt: str = "",
    ) -> List[Any]:
        tic = time.time()
        res = self.backend.transcribe(audio, speech_array_indices, lang, prompt)
        logging.info(f"Done transcription in {time.time() - tic:.1f} sec")
        return res
