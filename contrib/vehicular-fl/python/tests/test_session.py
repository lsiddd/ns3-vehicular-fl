# SPDX-License-Identifier: GPL-2.0-only
"""Exercise the training protocol without downloading CIFAR or starting ns-3."""

import tempfile
import unittest
from pathlib import Path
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
        with patch.object(self.session.strategy, "select", return_value=[1, 2]):
            with self.assertRaises(ValueError):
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
