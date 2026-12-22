"""Causality and action-state checks, independent of model weights."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from inference.controller import bounded_history, messages_for
from inference.demo import replay
from inference.video import floor_samples, run, samples
from training.hard_semantics import pending


class StreamTests(unittest.TestCase):
    def test_withdrawal_and_retry(self):
        rows = list(replay())
        self.assertEqual([r[3] for r in rows], ["prep", "cancel", "prep", "commit"])
        self.assertEqual([r[4] for r in rows], [True, False, True, False])

    def test_history_limit(self):
        history = [{"t": i, "state": "idle"} for i in range(120)]
        history[0]["state"] = "commit"
        history[4]["state"] = "prep"
        visible = bounded_history(history)
        self.assertEqual([r["t"] for r in visible], [0, 4] + list(range(56, 120)))
        self.assertTrue(pending(visible))

    def test_online_prompt(self):
        image = object()
        messages = messages_for("Alert me.", 0, 1, [], [image], [1])
        self.assertIs(messages[1]["content"][2]["image"], image)
        self.assertNotIn("reviewer note", str(messages))
        for stamp, hist in [(2, []), (0, [{"t": 1, "state": "prep"}])]:
            with self.assertRaises(ValueError):
                messages_for("Alert me.", 0, 1, hist, [image], [stamp])

    def test_floor_timestamps(self):
        frames = [(0, "a"), (0.9, "b"), (1.1, "c"), (2.9, "d"), (3, "e")]
        self.assertEqual(
            list(floor_samples(frames)), [(0, 0, "a"), (1, 0.9, "b"), (2, 1.1, "c"), (3, 3, "e")]
        )
        with self.assertRaises(ValueError):
            list(floor_samples([(0.5, "late")]))

    def test_first_commit(self):
        class Scripted:
            def step(self, now, images, times):
                assert times == list(range(max(0, now - 16), now + 1))
                assert images == times
                return ("commit" if now in (18, 20) else "idle"), {}

        self.assertEqual(run(Scripted(), ((i, i, i) for i in range(25)), 0, None), [18])
        self.assertEqual(run(Scripted(), ((i, i, i) for i in range(25)), 0, 20, True), [18, 20])

    @unittest.skipUnless(find_spec("av") and find_spec("PIL"), "PyAV and Pillow required")
    def test_media(self):
        import av
        from PIL import Image

        from training.data import load_images

        with TemporaryDirectory() as root:
            path = str(Path(root) / "boundary.mp4")
            with av.open(path, "w") as video:
                stream = video.add_stream("mpeg4", rate=4)
                stream.codec_context.width, stream.codec_context.height = 32, 32
                for i in range(9):
                    image = Image.new("RGB", (32, 32), (16 * i,) * 3)
                    for packet in stream.encode(av.VideoFrame.from_image(image)):
                        video.mux(packet)
                for packet in stream.encode():
                    video.mux(packet)
            ticks, pts, frames = zip(*samples(path))
            self.assertEqual(ticks, (0, 1, 2))
            self.assertEqual(pts, ticks)
            self.assertAlmostEqual(frames[1].getpixel((0, 0))[0], 64, delta=5)
            _, pts = load_images({"kind": "video", "media": path, "times": [0, 0.9, 1.2, 2]})
            self.assertEqual(pts, [0, 0.75, 1, 2])
