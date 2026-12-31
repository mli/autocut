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
        "--asr-backend",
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
    engine = Transcribe(asr_backend="sensevoice", device="cuda")
    assert backend.call_args.kwargs["device"] == "cuda"
    backend.return_value.generate.return_value = [{"text": "", "timestamp": []}]
    result = engine.run(np.zeros(16000, dtype=np.float32), lang)
    assert backend.return_value.generate.call_args.kwargs["language"] == expected
    assert engine.format_results_to_srt(result) == []


def test_invalid_options_and_missing_timestamps(backend):
    with pytest.raises(ValueError, match="VAD"):
        Transcribe(asr_backend="sensevoice", vad=False)
    engine = Transcribe(asr_backend="sensevoice")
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
        Transcribe(asr_backend="sensevoice")


def test_non_speech_tags_with_no_sentences(backend):
    engine = Transcribe(asr_backend="sensevoice")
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
            "--asr-backend",
            "sensevoice",
            "--lang",
            "German",
        ],
    )
    with pytest.raises(ValueError, match="supports"):
        main()
    backend.assert_not_called()


@pytest.mark.parametrize("channels", [1, 2])
def test_channels_first_preserves_sample_times(backend, channels):
    samples = np.stack([np.full(64000, i, dtype=np.float32) for i in range(channels)])
    backend.return_value.generate.return_value = [
        {"sentence_info": [{"start": 250, "end": 4100, "text": "保留"}]}
    ]
    engine = Transcribe(asr_backend="sensevoice")
    result = engine.run(samples, "zh")
    assert result[0]["origin_timestamp"] == {"start": 0, "end": 64000}
    np.testing.assert_array_equal(
        backend.return_value.generate.call_args.kwargs["input"], samples.mean(axis=0)
    )
    (cue,) = engine.format_results_to_srt(result)
    assert (cue.start.total_seconds(), cue.end.total_seconds()) == (0.25, 4.0)


def test_invalid_layout_is_not_silently_flattened(backend):
    engine = Transcribe(asr_backend="sensevoice")
    with pytest.raises(ValueError, match="channels-first"):
        engine.run(np.zeros((64000, 2)), "zh")
    backend.return_value.generate.assert_not_called()


@pytest.mark.parametrize("fail", [True, False])
def test_loading_restores_random_and_thread_settings(backend, fail):
    import random
    import torch

    def build(**kwargs):
        random.seed(999)
        np.random.seed(999)
        torch.manual_seed(999)
        torch.set_num_threads(2 if before == 1 else 1)
        if fail:
            raise RuntimeError("load failed")
        return Mock()

    backend.side_effect = build
    before = torch.get_num_threads()
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    if fail:
        with pytest.raises(RuntimeError, match="load failed"):
            Transcribe(asr_backend="sensevoice")
    else:
        Transcribe(asr_backend="sensevoice")
    assert random.getstate() == python_state
    np.testing.assert_equal(np.random.get_state(), numpy_state)
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert torch.get_num_threads() == before


@pytest.mark.parametrize(
    "flags", [[], ["--whisper-mode", "whisper"], ["--asr-backend", "whisper"]]
)
def test_whisper_cli_selection(flags, backend, tmp_path):
    with patch("autocut.whisper_model.WhisperModel") as model, patch.object(
        sys, "argv", ["autocut", "-t", str(tmp_path / "in.wav"), "--vad", "0", *flags]
    ), patch("autocut.utils.load_audio", return_value=np.zeros(16000)):
        model.return_value.gen_srt.return_value = []
        main()
    model.return_value.load.assert_called_once_with("small", None)
    model.return_value.transcribe.assert_called_once()
    backend.assert_not_called()


def test_whisper_api_preserves_default_and_positional_arguments(backend):
    with patch("autocut.whisper_model.WhisperModel") as model:
        Transcribe()
        model.return_value.load.assert_called_once_with("small", None)
    with patch("autocut.whisper_model.FasterWhisperModel") as model:
        Transcribe("faster", "tiny", False, "cpu")
        model.return_value.load.assert_called_once_with("tiny", "cpu")
    backend.assert_not_called()


def test_conflicting_selectors_are_rejected(backend):
    with pytest.raises(ValueError, match="either"):
        Transcribe(asr_backend="sensevoice", whisper_mode="whisper")
    with patch.object(
        sys,
        "argv",
        [
            "autocut",
            "-t",
            "test.wav",
            "--asr-backend",
            "sensevoice",
            "--whisper-mode",
            "whisper",
        ],
    ), pytest.raises(SystemExit):
        main()
    backend.assert_not_called()
