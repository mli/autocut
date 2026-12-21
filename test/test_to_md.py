import logging
from unittest.mock import patch

from autocut.main import main
from autocut.utils import trans_srt_to_md

SAMPLE_SRT = "1\n00:00:00,000 --> 00:00:02,000\nHello AutoCut\n"


def test_to_md_does_not_overwrite_existing_md_without_force(tmp_path):
    srt_path = tmp_path / "sample.srt"
    md_path = tmp_path / "sample.md"
    edited_md = (
        "- [x] <-- Mark if you are done editing.\n\n"
        "- [x] [1,00:00]   Hello AutoCut\n"
    )
    srt_path.write_text(SAMPLE_SRT, encoding="utf-8")
    md_path.write_text(edited_md, encoding="utf-8")

    with patch("sys.argv", ["autocut", "-m", str(srt_path)]):
        main()

    assert md_path.read_text(encoding="utf-8") == edited_md


def test_to_md_overwrites_existing_md_with_force(tmp_path):
    srt_path = tmp_path / "sample.srt"
    md_path = tmp_path / "sample.md"
    srt_path.write_text(SAMPLE_SRT, encoding="utf-8")
    md_path.write_text("stale user content\n", encoding="utf-8")

    with patch("sys.argv", ["autocut", "-m", "--force", str(srt_path)]):
        main()

    content = md_path.read_text(encoding="utf-8")
    assert "- [ ] <-- Mark if you are done editing." in content
    assert "[1,00:00]" in content
    assert "Hello AutoCut" in content


def test_non_srt_input_aborts_without_decoding_or_writing_md(tmp_path, caplog):
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"\xff\xfe\x00\x80not-utf8-text")

    with caplog.at_level(logging.CRITICAL):
        trans_srt_to_md("utf-8", False, str(video_path))

    assert "only .srt file is supported" in caplog.text
    assert not (tmp_path / "clip.md").exists()


def test_cli_to_md_accepts_uppercase_srt_and_video_in_either_order(tmp_path, caplog):
    for idx, reverse_order in enumerate((False, True)):
        case_dir = tmp_path / f"case_{idx}"
        case_dir.mkdir()
        srt_path = case_dir / "SAMPLE.SRT"
        video_path = case_dir / "CLIP.MP4"
        srt_path.write_text(SAMPLE_SRT, encoding="utf-8")
        video_path.write_bytes(b"\xff\xfe\x00\x80binary-video")

        inputs = (
            [str(video_path), str(srt_path)]
            if reverse_order
            else [str(srt_path), str(video_path)]
        )
        caplog.clear()
        with caplog.at_level(logging.CRITICAL):
            with patch("sys.argv", ["autocut", "-m", *inputs]):
                main()

        assert caplog.text == ""
        md_content = (case_dir / "SAMPLE.md").read_text(encoding="utf-8")
        assert '<source src="CLIP.MP4"' in md_content
        assert "Hello AutoCut" in md_content
