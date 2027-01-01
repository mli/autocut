import logging
import os
import unittest
from unittest.mock import call, patch

import pytest
from parameterized import parameterized, param

from autocut.cut import Cutter
from config import TestArgs, TEST_MEDIA_PATH, TEST_MEDIA_FILE_SIMPLE, TEST_CONTENT_PATH


class TestCut(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        logging.info("检查测试文件是否正常存在")
        scan_file = os.listdir(TEST_MEDIA_PATH)
        logging.info(
            "应存在文件列表："
            + str(TEST_MEDIA_FILE_SIMPLE)
            + "  扫描到文件列表："
            + str(scan_file)
        )
        for file in TEST_MEDIA_FILE_SIMPLE:
            assert file in scan_file

    def tearDown(self):
        for file in TEST_MEDIA_FILE_SIMPLE:
            namepart = os.path.join(
                TEST_MEDIA_PATH, os.path.splitext(file)[0] + "_cut."
            )
            if os.path.exists(namepart + "mp4"):
                os.remove(namepart + "mp4")
            if os.path.exists(namepart + "mp3"):
                os.remove(namepart + "mp3")

    @parameterized.expand([param(file) for file in TEST_MEDIA_FILE_SIMPLE])
    def test_srt_cut(self, file_name):
        args = TestArgs()
        args.inputs = [
            os.path.join(TEST_MEDIA_PATH, file_name),
            os.path.join(TEST_CONTENT_PATH, "test_srt.srt"),
        ]
        cut = Cutter(args)
        cut.run()
        namepart = os.path.join(
            TEST_MEDIA_PATH, os.path.splitext(file_name)[0] + "_cut."
        )
        self.assertTrue(
            os.path.exists(namepart + "mp4") or os.path.exists(namepart + "mp3")
        )

    @parameterized.expand([param(file) for file in TEST_MEDIA_FILE_SIMPLE])
    def test_md_cut(self, file_name):
        args = TestArgs()
        args.inputs = [
            TEST_MEDIA_PATH + file_name,
            os.path.join(TEST_CONTENT_PATH, "test.srt"),
            os.path.join(TEST_CONTENT_PATH, "test_md.md"),
        ]
        cut = Cutter(args)
        cut.run()
        namepart = os.path.join(
            TEST_MEDIA_PATH, os.path.splitext(file_name)[0] + "_cut."
        )
        self.assertTrue(
            os.path.exists(namepart + "mp4") or os.path.exists(namepart + "mp3")
        )


@pytest.mark.parametrize(
    ("middle", "last_start", "expected"),
    [
        ("- [ ] [2,00:01] B", "400", [(0, 1), (1.4, 2)]),
        ("- [x] [2,00:01] B", "400", [(0, 2)]),
        ("", "400", [(0, 2)]),
        ("", "499", [(0, 2)]),
        ("", "500", [(0, 1), (1.5, 2)]),
        (None, "400", [(0, 2)]),
    ],
)
def test_cut_short_gap(tmp_path, middle, last_start, expected):
    # Use nonconsecutive IDs in time order and put the last cue first in the file.
    srt = tmp_path / "clip.srt"
    srt.write_text(
        f"7\n00:00:01,{last_start} --> 00:00:02,000\nC\n\n"
        "1\n00:00:00,000 --> 00:00:01,000\nA\n\n"
        + ("2\n00:00:01,100 --> 00:00:01,300\nB\n" if middle else ""),
        encoding="utf-8",
    )
    args = TestArgs()
    args.inputs = [str(tmp_path / "clip.wav"), str(srt)]
    if middle is not None:
        md = tmp_path / "clip.md"
        md.write_text(
            "- [x] <-- Mark if you are done editing.\n"
            f"- [x] [1,00:00] A\n{middle}\n- [x] [7,00:01] C\n",
            encoding="utf-8",
        )
        args.inputs.append(str(md))

    with patch("autocut.cut.editor") as editor:
        editor.AudioFileClip.return_value.duration = 2.0
        editor.concatenate_audioclips.return_value.duration = 2.0
        Cutter(args).run()
    assert editor.AudioFileClip.return_value.subclip.call_args_list == [
        call(start, end) for start, end in expected
    ]
