import unittest
from unittest.mock import Mock, patch

import numpy as np

from autocut.whisper_model import WhisperModel


class InlinePool:
    """Runs apply_async inline with Pool's calling convention (func, args)."""

    def __init__(self, processes=None):
        pass

    def apply_async(self, func, args=(), callback=None):
        result = Mock()
        result.get.return_value = func(*args)
        if callback is not None:
            callback(result.get.return_value)
        return result

    def close(self):
        pass

    def join(self):
        pass


class TestWhisperCpuPool(unittest.TestCase):
    def test_cpu_device_with_several_speech_segments(self):
        # --device cpu runs the speech segments through a process pool; VAD
        # normally yields more than one segment for a recording with pauses.
        model = WhisperModel()
        model.device = "cpu"
        model.whisper_model = Mock()
        model.whisper_model.transcribe.side_effect = lambda *a, **k: {
            "segments": [{"start": 0.0, "end": 1.0, "text": "你好"}]
        }
        audio = np.zeros(16000 * 10, dtype=np.float32)
        speech = [
            {"start": 0, "end": 16000 * 3},
            {"start": 16000 * 5, "end": 16000 * 8},
        ]

        with patch("multiprocessing.Pool", InlinePool):
            results = model.transcribe(audio, speech, "zh", None)

        self.assertEqual([r["origin_timestamp"] for r in results], speech)
        self.assertEqual(model.whisper_model.transcribe.call_count, 2)
        first_audio = model.whisper_model.transcribe.call_args_list[0].args[0]
        self.assertEqual(len(first_audio), 16000 * 3)


if __name__ == "__main__":
    unittest.main()
