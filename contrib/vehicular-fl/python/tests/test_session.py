# SPDX-License-Identifier: GPL-2.0-only
"""Exercise the training protocol without downloading CIFAR or starting ns-3."""

import tempfile
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from vehicular_fl.learning import LearningSession, TrainingConfig


class SessionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.output = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.evaluate = self.enterContext(
            patch(
                "vehicular_fl.learning.evaluate",
                return_value={
                    "test_accuracy": 0.5,
                    "test_loss": 1.0,
                    "test_examples": 8,
                },
            )
        )
        self.session = LearningSession(
            SimpleNamespace(classes=10),
            TrainingConfig(1, 4, 0.01),
            {1: np.arange(4), 2: np.arange(4, 8)},
            "fedavg",
            7,
            self.output,
        )

    def assign(self, number, ready):
        return self.session.handle(
            {"type": "ASSIGN", "round": number, "ready": ready, "target": 1}, b""
        )

    def finish(self, number, aggregate):
        result, _ = self.session.handle(
            {"type": "FINISH", "round": number, "aggregate": aggregate}, b""
        )
        return result

    def test_empty_cohort_still_requires_exactly_one_finish(self):
        with self.assertRaises(ValueError):
            self.finish(0, False)
        self.assertEqual(self.assign(1, []), ({"vehicles": []}, b""))
        with self.assertRaises(ValueError):
            self.assign(2, [1])
        self.assertEqual(self.finish(1, False)["model_version"], 0)
        with self.assertRaises(ValueError):
            self.finish(1, False)
        self.assign(2, [2])

    def test_invalid_selection_does_not_advance_the_round(self):
        with self.assertRaises(ValueError):
            self.assign(1, [3])
        with (
            patch.object(self.session.strategy, "select", return_value=[1, 2]),
            self.assertRaises(ValueError),
        ):
            self.assign(1, [1, 2])
        self.assertEqual(self.assign(1, [1])[0]["vehicles"], [1])

    def test_skipped_round_discards_updates_and_preserves_checkpoint(self):
        _, base = self.assign(1, [1])
        request = {"round": 1, "vehicle": 1}
        self.session.trainer.train = Mock(return_value=base)
        with self.assertRaises(ValueError):
            self.session.handle(dict(request, type="TRAIN"), base[:-1])
        _, update = self.session.handle(dict(request, type="TRAIN"), base)
        accept = dict(request, type="ACCEPT", samples=4)
        self.assertFalse(self.session.handle(accept, update[:-1])[0]["accepted"])
        self.assertTrue(self.session.handle(accept, update)[0]["accepted"])
        self.assertFalse(self.session.handle(accept, update)[0]["accepted"])
        self.assertEqual(self.finish(1, False)["model_version"], 0)
        self.assertEqual(self.assign(2, [2])[1], base)
        self.assertFalse(self.session.updates)
        self.assertFalse((self.output / "model-0001.bin").exists())
        self.evaluate.assert_called_once()

    def aggregate(self, number):
        _, base = self.assign(number, [1])
        fields = {"type": "ACCEPT", "round": number, "vehicle": 1, "samples": 4}
        self.assertTrue(self.session.handle(fields, base)[0]["accepted"])
        return self.finish(number, True)

    def test_every_second_version_and_final_skipped_round(self):
        self.session.rounds = 5
        self.session.eval_every = 2
        first = self.aggregate(1)
        self.assertIsNone(first["test_accuracy"])
        self.assertIsNone(first["test_loss"])
        self.assertEqual(first["test_examples"], 0)
        self.assertTrue((self.output / "model-0001.bin").is_file())
        self.assign(2, [])
        self.assertIsNone(self.finish(2, False)["test_accuracy"])
        self.assertEqual(self.aggregate(3)["test_accuracy"], 0.5)
        self.assertIsNone(self.aggregate(4)["test_accuracy"])
        self.assign(5, [])
        self.assertEqual(self.finish(5, False)["test_accuracy"], 0.5)
        self.assertEqual(self.evaluate.call_count, 3)

    def test_final_only_does_not_reuse_previous_version_metrics(self):
        self.session.rounds = 2
        self.session.eval_every = 0
        self.assertIsNone(self.aggregate(1)["test_accuracy"])
        self.evaluate.return_value = {
            "test_accuracy": 0.75,
            "test_loss": 0.6,
            "test_examples": 8,
        }
        self.assertEqual(self.aggregate(2)["test_accuracy"], 0.75)
        self.assertEqual(self.evaluate.call_count, 2)

    def test_default_evaluates_each_version_exactly_once(self):
        self.assertEqual(self.aggregate(1)["test_examples"], 8)
        self.assign(2, [])
        self.assertEqual(self.finish(2, False)["test_examples"], 8)
        self.assertEqual(self.evaluate.call_count, 2)

    def test_wall_times_count_work_only_when_it_runs(self):
        self.aggregate(1)
        self.assign(2, [])
        self.finish(2, False)
        timings = self.session.timings.snapshot()
        self.assertEqual(timings["checkpoint"]["calls"], 2)
        for name in ("initial_evaluation", "aggregation", "evaluation"):
            self.assertEqual(timings[name]["calls"], 1)
            self.assertGreaterEqual(timings[name]["wall_s"], 0.0)
        self.assertNotIn("training", timings)

    def test_background_result_can_only_be_collected_once(self):
        self.session.pool = self.enterContext(ThreadPoolExecutor(max_workers=1))
        _, base = self.assign(1, [1])
        submitted = {"type": "SUBMIT", "round": 1, "vehicle": 1}
        collect = dict(submitted, type="COLLECT")
        release = Event()

        def train(*args):
            if not release.wait(5):
                raise TimeoutError("submission blocked the simulation")
            return base

        self.session.trainer.train = Mock(side_effect=train)
        try:
            self.assertEqual(self.session.handle(submitted, base), ({}, b""))
            with self.assertRaises(ValueError):
                self.session.handle(submitted, base)
            accept = dict(submitted, type="ACCEPT", samples=4)
            self.assertFalse(self.session.handle(accept, base)[0]["accepted"])
        finally:
            release.set()
        self.assertEqual(self.session.handle(collect, b""), ({}, base))
        with self.assertRaises(ValueError):
            self.session.handle(collect, b"")
        with self.assertRaises(ValueError):
            self.session.handle(submitted, base)
        self.assertTrue(self.session.handle(accept, base)[0]["accepted"])
        self.finish(1, True)
        self.assertEqual(self.session.timings.snapshot()["training_wait"]["calls"], 1)

    def test_round_end_drops_uncollected_jobs(self):
        _, base = self.assign(1, [1])
        submitted = {"type": "SUBMIT", "round": 1, "vehicle": 1}
        with self.assertRaises(ValueError):
            self.session.handle(submitted, base)
        job = Future()
        self.session.pool = Mock()
        self.session.pool.submit.return_value = job
        self.session.handle(submitted, base)
        self.finish(1, False)
        self.assertTrue(job.cancelled())
        self.assign(2, [1])
        for number in (1, 2):
            with self.assertRaises(ValueError):
                self.session.handle(dict(submitted, type="COLLECT", round=number), b"")
        self.session.handle(dict(submitted, round=2), base)

    def test_background_error_is_reported_on_collection(self):
        self.session.pool = self.enterContext(ThreadPoolExecutor(max_workers=1))
        self.session.trainer.train = Mock(side_effect=RuntimeError("training failed"))
        _, base = self.assign(1, [1])
        request = {"type": "SUBMIT", "round": 1, "vehicle": 1}
        self.session.handle(request, base)
        with self.assertRaisesRegex(RuntimeError, "training failed"):
            self.session.handle(dict(request, type="COLLECT"), b"")
