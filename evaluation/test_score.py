"""Small synthetic cases covering timing boundaries and aggregation."""

import unittest

from evaluation.score import first_commit, score


class TimingTests(unittest.TestCase):
    def test_pa_first_commit(self):
        times = [[1, 2], [2], [4], [5], []]
        gold = [{"id": i, "answer": [2, 4]} for i in range(len(times))]
        rows = [{"id": i, "commit_times": t} for i, t in enumerate(times)]
        result = score("pa", gold, rows[::-1])
        self.assertEqual(result["sample_weighted_accuracy_pct"], 40)
        self.assertEqual(result["outcomes"], dict(early=1, correct=2, late=1, silent=1))

    def test_ipi_category_weighting(self):
        categories = ("Action", "Action", "Event", "Object", "Text")
        gold = [
            {"id": i, "task": "PT/" + cat, "answer": [{"trigger_time": 7}]}
            for i, cat in enumerate(categories)
        ]
        rows = [{"id": i, "commit_times": t} for i, t in enumerate([[6], [8], [5], [9], []])]
        result = score("ipi", gold, rows)
        self.assertEqual(result["sample_weighted_accuracy_pct"], 40)
        self.assertEqual(result["category_macro_accuracy_pct"], 25)

    def test_continuous_decisions(self):
        steps = [
            {"t": t, "state": s}
            for t, s in enumerate(("prep", "idle", "cancel", "commit"), start=5)
        ]
        self.assertEqual(first_commit({"decisions": steps}, 5, 10), 8)
        self.assertIsNone(first_commit({"decisions": steps[:-1]}, 5, 7))
        for invalid in (steps[:-1], steps[1:], steps[2:], steps + steps):
            with self.assertRaises(ValueError):
                first_commit({"decisions": invalid}, 5, 10)

    def test_invalid_inputs(self):
        gold = [{"id": "a", "answer": [1, 2]}]
        row = {"id": "a", "commit_times": [1]}
        for rows in (
            [],
            [row, row],
            [dict(row, complete=False)],
            [dict(row, id="b")],
            [dict(row, protocol="official_window")],
            [dict(row, commit_times=[2, 1])],
        ):
            with self.assertRaises(ValueError):
                score("pa", gold, rows)

    def test_turn_taking(self):
        rows = [
            {"state": "prep"},
            {"state": "commit"},
            {"pred": ""},
            {"pred": "<2>extra"},
            {"pred": " <2>"},
        ]
        gold = [{"id": i} for i in range(len(rows))]
        result = score("pt", gold, [dict(row, id=i) for i, row in enumerate(rows)])
        self.assertEqual(result["correct"], 3)


class LiveProTests(unittest.TestCase):
    def test_stream_clock_and_first_response(self):
        tasks = ["onset_response", "window_response", "anomaly_alert", "sustained_silence"]
        gold = [
            {
                "id": i,
                "subtask": task,
                "scoring": {"response_window": [4, 5]},
                "targets": [{"chunk_idx": t} for t in (1, 4, 5, 6)],
            }
            for i, task in enumerate(tasks)
        ]
        rows = [
            {
                "id": i,
                "predictions": [
                    {"chunk_idx": t, "spoke": t == first}
                    for t in (1, 4, 5)
                    if first is None or t <= first
                ],
            }
            for i, first in enumerate((1, 4, 5, None))
        ]
        result = score("livepro", gold, rows)
        self.assertEqual(result["correct"], 2)
        self.assertEqual(result["task_macro_accuracy_pct"], 50)
        rows[0]["predictions"].append({"chunk_idx": 4, "spoke": True})
        with self.assertRaises(ValueError):
            score("livepro", gold, rows)

    def test_alert_and_silence(self):
        gold = [
            {
                "id": 0,
                "subtask": "event_sensitivity",
                "scoring": {},
                "targets": [
                    {"chunk_idx": 1, "score_as": "silence"},
                    {"chunk_idx": 3, "score_as": "speak", "alert_index": 0},
                ],
            }
        ]
        for early, spoke, expected in [(True, True, 0), (False, False, 0), (False, True, 1)]:
            rows = [
                {
                    "id": 0,
                    "predictions": [
                        {"chunk_idx": 1, "spoke": early},
                        {"chunk_idx": 3, "spoke": spoke},
                    ],
                }
            ]
            self.assertEqual(score("livepro", gold, rows)["correct"], expected)

    def test_es_pools_alerts_and_contiguous_silence_segments(self):
        targets = [{"chunk_idx": t, "score_as": "silence"} for t in (1, 2, 4)]
        targets.append({"chunk_idx": 6, "score_as": "speak", "alert_index": 0})
        gold = [
            {"id": i, "subtask": "event_sensitivity", "scoring": {}, "targets": targets}
            for i in (0, 1)
        ]
        rows = [
            {"id": i, "predictions": [{"chunk_idx": t, "spoke": t in spoken} for t in (1, 2, 4, 6)]}
            for i, spoken in enumerate(({1, 6}, set()))
        ]
        gold.append(
            {
                "id": 2,
                "subtask": "onset_response",
                "targets": [{"chunk_idx": 1}],
                "scoring": {"response_window": [1, 3]},
            }
        )
        rows.append({"id": 2, "predictions": [{"chunk_idx": 1, "spoke": True}]})
        result = score("livepro", gold, rows)
        stats = result["per_task"]["respond_only_at_first_evidence"]
        self.assertEqual(stats["correct"], 0)
        self.assertEqual(stats["response_turns"], 2)
        self.assertEqual(stats["silence_segments"], 4)
        self.assertEqual(stats["silence_segments_clean"], 3)
        expected = 100 * (0.5 * 0.75) ** 0.5
        self.assertAlmostEqual(stats["score_pct"], expected)
        self.assertAlmostEqual(result["headline_avg_pct"], (expected + 100) / 2)
        self.assertEqual(result["task_macro_accuracy_pct"], 50)

    def test_last_announced_count(self):
        gold = [
            {
                "id": 0,
                "subtask": "duplicate_counting",
                "scoring": {"total_reps": 2},
                "stream": [{"chunk_idx": t} for t in range(4)],
                "excluded_turns": [{"chunk_idx": 0}],
            }
        ]
        turns = [
            {"chunk_idx": t, "spoke": True, "count": count}
            for t, count in enumerate((1, 2, None), 1)
        ]
        rows = [{"id": 0, "predictions": turns}]
        self.assertEqual(score("livepro", gold, rows)["correct"], 1)
        turns[-1]["count"] = 3
        self.assertEqual(score("livepro", gold, rows)["correct"], 0)
        turns.pop()
        with self.assertRaises(ValueError):
            score("livepro", gold, rows)
