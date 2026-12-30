import sys
from unittest.mock import Mock, patch

import numpy as np
import pytest
import srt

from autocut import Transcribe
from autocut.main import main
from autocut.utils import MD


@pytest.fixture
def backend(monkeypatch):
    module = Mock()
    monkeypatch.setitem(sys.modules, "funasr", module)
    return module.AutoModel


def test_cli_writes_timed_subtitles_and_editable_markdown(backend, tmp_path):
    video = tmp_path / "demo.mp4"
    waveform = np.zeros(64000, dtype=np.float32)
    backend.return_value.generate.return_value = [
        {
            "sentence_info": [
                {"start": 250, "end": 750, "text": "开始。"},
                {"start": 2250, "end": 4100, "text": "学校で買う。"},
            ]
        }
    ]
    args = [
        "autocut",
        "-t",
        str(video),
        "--whisper-mode",
        "sensevoice",
        "--lang",
        "auto",
    ]
    with patch.object(sys, "argv", args), patch(
        "autocut.utils.load_audio", return_value=waveform
    ):
        main()

    backend.assert_called_once()
    assert backend.call_args.kwargs["vad_model"] == "fsmn-vad"
    assert backend.call_args.kwargs["device"] == "cpu"
    params = backend.return_value.generate.call_args.kwargs
    assert params["input"] is waveform
    assert params["language"] == "auto"
    assert params["sentence_timestamp"] == "vad"

    subtitles = list(srt.parse(video.with_suffix(".srt").read_text(encoding="utf-8")))
    assert [
        (s.start.total_seconds(), s.end.total_seconds(), s.content) for s in subtitles
    ] == [
        (0.25, 0.75, "开始。"),
        (0.75, 2.25, "< No Speech >"),
        (2.25, 4.0, "学校で買う。"),
    ]
    tasks = MD(str(video.with_suffix(".md")), "utf-8").tasks()
    assert len(tasks) == 4
    assert tasks[3][1].startswith("[3,00:02]") and "学校で買う。" in tasks[3][1]


@pytest.mark.parametrize(
    ("lang", "expected"),
    [("zh", "zh"), ("en", "en"), ("yue", "yue"), ("Japanese", "ja"), ("Korean", "ko")],
)
def test_public_transcribe_and_silence(backend, lang, expected):
    engine = Transcribe(whisper_mode="sensevoice", device="cuda")
    assert backend.call_args.kwargs["device"] == "cuda"
    backend.return_value.generate.return_value = [{"text": "", "timestamp": []}]
    result = engine.run(np.zeros(16000, dtype=np.float32), lang)
    assert backend.return_value.generate.call_args.kwargs["language"] == expected
    assert engine.format_results_to_srt(result) == []


def test_invalid_options_and_missing_timestamps(backend):
    with pytest.raises(ValueError, match="VAD"):
        Transcribe(whisper_mode="sensevoice", vad=False)
    engine = Transcribe(whisper_mode="sensevoice")
    audio = np.zeros(16000, dtype=np.float32)
    with pytest.raises(ValueError, match="prompt"):
        engine.run(audio, "zh", "terms")
    with pytest.raises(ValueError, match="supports"):
        engine.run(audio, "German")
    backend.return_value.generate.return_value = [{"text": "hello"}]
    with pytest.raises(RuntimeError, match="timestamps"):
        engine.run(audio, "en")


def test_missing_optional_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "funasr", None)
    with pytest.raises(ImportError, match=r"\.\[sensevoice\]"):
        Transcribe(whisper_mode="sensevoice")


def test_non_speech_tags_with_no_sentences(backend):
    engine = Transcribe(whisper_mode="sensevoice")
    backend.return_value.generate.return_value = [
        {"text": "<|nospeech|><|NEUTRAL|>", "sentence_info": []}
    ]
    assert engine.format_results_to_srt(engine.run(np.zeros(16000), "auto")) == []


def test_cli_rejects_unsupported_language_before_loading(backend, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "autocut",
            "-t",
            "sample.mp4",
            "--whisper-mode",
            "sensevoice",
            "--lang",
            "German",
        ],
    )
    with pytest.raises(ValueError, match="supports"):
        main()
    backend.assert_not_called()
