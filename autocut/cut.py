import logging
import os
import re
from contextlib import ExitStack
from datetime import timedelta
from tempfile import TemporaryDirectory

import srt
from moviepy import editor

from . import rotation, utils


# Merge videos
class Merger:
    def __init__(self, args):
        self.args = args

    def write_md(self, videos):
        md = utils.MD(self.args.inputs[0], self.args.encoding)
        num_tasks = len(md.tasks())
        # Not overwrite if already marked as down or no new videos
        if md.done_editing() or num_tasks == len(videos) + 1:
            return

        md.clear()
        md.add_done_editing(False)
        md.add("\nSelect the files that will be used to generate `autocut_final.mp4`\n")
        base = lambda fn: os.path.basename(fn)
        for f in videos:
            md_fn = utils.change_ext(f, "md")
            video_md = utils.MD(md_fn, self.args.encoding)
            # select a few words to scribe the video
            desc = ""
            if len(video_md.tasks()) > 1:
                for _, t in video_md.tasks()[1:]:
                    m = re.findall(r"\] (.*)", t)
                    if m and "no speech" not in m[0].lower():
                        desc += m[0] + " "
                    if len(desc) > 50:
                        break
            md.add_task(
                False,
                f'[{base(f)}]({base(md_fn)}) {"[Edited]" if video_md.done_editing() else ""} {desc}',
            )
        md.write()

    def run(self):
        md_fn = self.args.inputs[0]
        md = utils.MD(md_fn, self.args.encoding)
        if not md.done_editing():
            return

        videos = []
        for m, t in md.tasks():
            if not m:
                continue
            m = re.findall(r"\[(.*)\]", t)
            if not m:
                continue
            fn = os.path.join(os.path.dirname(md_fn), m[0])
            logging.info(f"Loading {fn}")
            videos.append(editor.VideoFileClip(fn))

        dur = sum([v.duration for v in videos])
        logging.info(f"Merging into a video with {dur / 60:.1f} min length")

        merged = editor.concatenate_videoclips(videos)
        fn = os.path.splitext(md_fn)[0] + "_merged.mp4"
        merged.write_videofile(
            fn, audio_codec="aac", bitrate=self.args.bitrate
        )  # logger=None,
        logging.info(f"Saved merged video to {fn}")


# Cut media
class Cutter:
    def __init__(self, args):
        self.args = args

    def run(self):
        fns = {"srt": None, "media": None, "md": None}
        for fn in self.args.inputs:
            ext = os.path.splitext(fn)[1][1:]
            fns[ext if ext in fns else "media"] = fn

        assert fns["media"], "must provide a media filename"
        assert fns["srt"], "must provide a srt filename"

        is_video_file = utils.is_video(fns["media"].lower())
        outext = "mp4" if is_video_file else "mp3"
        output_fn = utils.change_ext(utils.add_cut(fns["media"]), outext)
        if utils.check_exists(output_fn, self.args.force):
            return

        with open(fns["srt"], encoding=self.args.encoding) as f:
            subs = list(srt.parse(f.read()))

        selected = None
        unchecked = set()
        if fns["md"]:
            md = utils.MD(fns["md"], self.args.encoding)
            if not md.done_editing():
                return
            selected = set()
            for mark, sent in md.tasks():
                m = re.match(r"\[(\d+)", sent.strip())
                if m:
                    (selected if mark else unchecked).add(int(m.group(1)))
            logging.info(f'Cut {fns["media"]} based on {fns["srt"]} and {fns["md"]}')
        else:
            logging.info(f'Cut {fns["media"]} based on {fns["srt"]}')

        # Merge short pauses, but never bridge a gap containing an unchecked cue.
        segments = []
        max_pause = timedelta(milliseconds=500)
        unchecked_end = timedelta()
        # A cue starting exactly at the next cut is not in the preceding gap.
        for sub in sorted(subs, key=lambda s: (s.start, s.index in unchecked)):
            if selected is not None and sub.index not in selected:
                if sub.index in unchecked and sub.start < sub.end:
                    unchecked_end = max(unchecked_end, sub.end)
                continue

            if segments:
                start, end = segments[-1]
                if sub.start <= end or (
                    unchecked_end <= end and sub.start - end < max_pause
                ):
                    segments[-1] = (start, max(end, sub.end))
                    continue
            segments.append((sub.start, sub.end))

        with ExitStack() as stack:
            media_path = fns["media"]
            if is_video_file and rotation.needs_rotation(media_path):
                temp_dir = stack.enter_context(TemporaryDirectory(prefix="autocut-"))
                rotated_path = os.path.join(temp_dir, "rotated.mp4")
                rotation.normalize(media_path, rotated_path)
                logging.info(
                    f"Applied display rotation of {media_path} to {rotated_path}"
                )
                media_path = rotated_path

            media = (
                editor.VideoFileClip(media_path, audio=False)
                if is_video_file
                else editor.AudioFileClip(media_path)
            )
            stack.callback(media.close)
            # Opening the audio reader can fail after the video reader is open.
            if is_video_file and media.reader.infos["audio_found"]:
                media.audio = editor.AudioFileClip(media_path)

            # Add a fade between two clips. Not quite necessary. keep code here for reference
            # fade = 0
            # segments = _expand_segments(segments, fade, 0, video.duration)
            # clips = [video.subclip(
            #         s['start'], s['end']).crossfadein(fade) for s in segments]
            # final_clip = editor.concatenate_videoclips(clips, padding = -fade)

            clips = [
                media.subclip(start.total_seconds(), end.total_seconds())
                for start, end in segments
            ]
            if is_video_file:
                final_clip: editor.VideoClip = editor.concatenate_videoclips(clips)
                logging.info(
                    f"Reduced duration from {media.duration:.1f} to {final_clip.duration:.1f}"
                )

                aud = final_clip.audio.set_fps(44100)
                final_clip = final_clip.without_audio().set_audio(aud)
                final_clip = final_clip.fx(editor.afx.audio_normalize)

                # an alternative to birate is use crf, e.g. ffmpeg_params=['-crf', '18']
                final_clip.write_videofile(
                    output_fn, audio_codec="aac", bitrate=self.args.bitrate
                )
            else:
                final_clip: editor.AudioClip = editor.concatenate_audioclips(clips)
                logging.info(
                    f"Reduced duration from {media.duration:.1f} to {final_clip.duration:.1f}"
                )

                final_clip = final_clip.fx(editor.afx.audio_normalize)
                final_clip.write_audiofile(
                    output_fn, codec="libmp3lame", fps=44100, bitrate=self.args.bitrate
                )

        logging.info(f"Saved media to {output_fn}")
