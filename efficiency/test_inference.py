"""CPU checks for the selector, action mask and speculative prefill scheduler."""

import importlib.util
import threading
import unittest

from efficiency import BSP, Episode, project_action, select_indices
from efficiency.prefill import Input, Prefix


class Prompt:
    def __init__(self, text):
        self.text = text
        self.length = len(text)

    def safe_limit(self, budget):
        return min(budget, self.length) if budget is not None else self.length

    def prefix_signature(self, n):
        return self.text[:n]


class ToyWorker:
    def __init__(self):
        self.generation_waiting = threading.Event()
        self.chunks = []

    def chunk(self, inp, start, end, prefix, phase):
        self.chunks.append((start, end))
        return Prefix(end, inp.prefix_signature(end), None, None)

    def answer(self, inp, prefix, max_new_tokens):
        return dict(
            reused_tokens=prefix.n if prefix else 0, first_visible_at=None, empty_output=True
        )


class TestInference(unittest.TestCase):
    def test_anchors(self):
        episode = Episode()
        episode.observe("prep", 5)
        episode.observe("idle", 6)
        episode.observe("prep", 7)
        self.assertEqual(episode.since, 5)
        indices = select_indices(list(range(1, 13)), 12, "sgtc", 6, episode.pending, episode.since)
        self.assertEqual(indices, [2, 3, 4, 8, 10, 11])
        episode.observe("cancel", 12)
        self.assertFalse(episode.pending)
        self.assertIsNone(episode.since)
        with self.assertRaises(ValueError):
            select_indices([1, 3], 2)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_spad(self):
        import torch

        h, vocab = torch.tensor([1.0, 2.0]), torch.arange(16.0).view(8, 2)
        ids = [2, 1, 3, 5]
        label, prob = project_action(h, vocab[ids], True)
        self.assertEqual(label, "cancel")
        torch.testing.assert_close(prob, (vocab @ h)[ids].softmax(0))
        label, prob = project_action(h, vocab[ids], False)
        self.assertEqual(label, "commit")
        self.assertEqual(prob[3].item(), 0.0)

    def test_image_budget(self):
        inp = Input("s", "q", {}, [], None, [(2, 5)], 6, "model", "")
        self.assertEqual(inp.safe_limit(4), 2)
        self.assertEqual(inp.safe_limit(5), 5)
        self.assertEqual(inp.safe_limit(10), 6)

    def test_prefill(self):
        worker = ToyWorker()
        engine = BSP(worker, budget=3, chunk_tokens=2)
        self.addCleanup(engine.shutdown)

        def prepare():
            engine.prep(lambda: Prompt("ABCD"))
            self.assertTrue(engine.job.done.wait(2))
            self.assertIsNone(engine.job.error)

        prepare()
        prepare()
        self.assertEqual(worker.chunks, [(0, 2), (2, 3)])
        self.assertEqual(engine.commit(lambda: Prompt("ABCX"))["reused_tokens"], 3)
        for text in ["ABXD", "AB"]:
            prepare()
            self.assertEqual(engine.commit(lambda text=text: Prompt(text))["reused_tokens"], 0)
        prepare()
        engine.cancel()
        self.assertEqual(engine.commit(lambda: Prompt("ABCD"))["reuse_reason"], "no_prep")


if __name__ == "__main__":
    unittest.main()
