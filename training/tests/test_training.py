"""CPU checks on illustrative inputs. No model, GPU or video files required."""

import math
import unittest
from importlib.util import find_spec

import numpy as np

from training.data import dynamic_target, example, hint
from training.sampling import replay_batch, select_das, select_uniform, sft_schedule


class TrainingTests(unittest.TestCase):
    def test_retarget(self):
        turn = dict(t=2, fact_phase="withdrawal", action="cancel", reviewed_fact="Hand withdrew.")
        row = dict(
            ask_time=0,
            question="Report the lift.",
            media="bag.mp4",
            observation_times=[0, 1, 2, 3],
            turns=[dict(t=1, action="prep"), turn],
        )
        self.assertEqual(example(row, 1)["target_id"], 3)
        state = example(row, 1, [])
        self.assertEqual(state["target_id"], 0)
        self.assertEqual(state["input"]["observations"]["times"], [0, 1, 2])
        self.assertNotIn(turn["reviewed_fact"], str(state["input"]))
        self.assertNotIn(turn["reviewed_fact"], hint(turn, 0, [], "action_only"))
        self.assertIn(turn["reviewed_fact"], hint(turn, 0, []))

    def test_event_history(self):
        turn = dict(fact_phase="fulfillment", frequency="each_event", event_start=5)
        self.assertEqual(dynamic_target(turn, [dict(t=3, state="commit")]), 2)
        self.assertEqual(dynamic_target(turn, [dict(t=5, state="commit")]), 0)
        turn["frequency"] = "once"
        self.assertEqual(dynamic_target(turn, [dict(t=3, state="commit")]), 0)

    def test_selection(self):
        pool = [
            dict(parent_group=i, target=t, action=a)
            for i in range(64)
            for t, a in [(3, 0), (2, 0), (2, 2), (0, 0)]
        ]
        for select in (select_das, select_uniform):
            batch = select(pool, 1)
            self.assertEqual(len({id(r) for r in batch}), 128)
            self.assertEqual(batch, select(pool, 1))
        self.assertEqual(sum(r["target"] != r["action"] for r in select_das(pool, 1)), 64)

    def test_sampling(self):
        pools = [range(i, i + 100) for i in (0, 100, 200)]
        batch = replay_batch(pools, np.random.default_rng(778))
        self.assertEqual(np.bincount(batch // 100).tolist(), [70, 26, 32])
        batch = sft_schedule(pools, 40, 1000, 731)
        self.assertEqual(len(batch), 1000)
        self.assertEqual(sum(reviewed for reviewed, _ in batch), 100)

    @unittest.skipUnless(find_spec("torch"), "PyTorch optional for CPU-only data tests")
    def test_losses(self):
        import torch

        from training.objectives import distillation_loss, hard_loss

        p = torch.tensor([0.1, 0.4, 0.5], requires_grad=True)
        for mode in ("reverse_kl", "forward_kl", "jsd"):
            q = torch.tensor([0.3, 0.2, 0.5], requires_grad=True)
            loss = distillation_loss(q.log(), p.log(), mode)
            loss.backward()
            self.assertIsNone(p.grad)
            self.assertGreater(float(q.grad.norm()), 0.0)
        q = torch.tensor([0.2, 0.1, 0.7, 0.0])
        loss = hard_loss(q.log(), dict(objective="commit_binary", target=0))
        self.assertAlmostEqual(float(loss), -math.log(0.3), places=6)
