# SPDX-License-Identifier: GPL-2.0-only
import socket
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from vehicular_fl.ipc import receive, send
from vehicular_fl.learning import (
    CifarCnn,
    FedAvg,
    ReceivedUpdate,
    TensorLayout,
    partition,
)
from vehicular_fl.mobility import NS, read_fcd


class LearningTests(unittest.TestCase):
    def test_partitions_are_disjoint_and_seeded(self):
        labels = np.tile(np.arange(10), 100)
        for method in ("iid", "dirichlet"):
            with self.subTest(method=method):
                one = partition(labels, [3, 1, 2], 21, method, 0.5)
                again = partition(labels, [1, 2, 3], 21, method, 0.5)
                np.testing.assert_array_equal(
                    np.sort(np.concatenate(list(one.values()))), np.arange(len(labels))
                )
                for vehicle, indices in one.items():
                    np.testing.assert_array_equal(indices, again[vehicle])

    def test_estimated_clients_are_selected_from_registered_ids(self):
        strategy = FedAvg(9)
        selection = strategy.select(3, [12, 4, 1, 9], 2)
        self.assertEqual(len(selection), 2)
        self.assertEqual(selection, strategy.select(3, [1, 4, 9, 12], 2))
        self.assertEqual(strategy.select(4, [], 2), [])

    def test_fedavg_uses_sample_counts(self):
        base = bytes(12)
        updates = [
            ReceivedUpdate(9, 6, np.array([5, 0, 16], dtype=np.float32)),
            ReceivedUpdate(2, 2, np.array([1, 4, 0], dtype=np.float32)),
        ]
        result = FedAvg(1).aggregate(base, updates)
        np.testing.assert_array_equal(np.frombuffer(result, dtype="<f4"), [4, 1, 12])

    def test_model_codec_round_trips_both_class_counts(self):
        torch.set_num_threads(1)
        layouts = []
        for classes in (10, 100):
            with self.subTest(classes=classes):
                model = CifarCnn(classes)
                layout = TensorLayout(model)
                payload = layout.encode(model)
                restored = CifarCnn(classes)
                layout.load(restored, payload)
                self.assertEqual(payload, layout.encode(restored))
                self.assertEqual(len(payload), layout.size)
                for invalid in (
                    payload[:-1],
                    np.array([np.nan], dtype="<f4").tobytes() + payload[4:],
                ):
                    with self.assertRaises(ValueError):
                        layout.decode(invalid)
                layouts.append(layout)
        self.assertNotEqual(layouts[0].digest, layouts[1].digest)


class InputTests(unittest.TestCase):
    def test_ipc_framing(self):
        left, right = socket.socketpair()
        with left, right:
            send(left, {"type": "TRAIN", "request_id": 5}, b"\x00\xfa")
            fields, body = receive(right)
            self.assertEqual(fields["request_id"], 5)
            self.assertEqual(body, b"\x00\xfa")
            left.sendall(b"\xff\xff\xff\xff")
            with self.assertRaises(ValueError):
                receive(right)

    def test_fcd_does_not_interpolate_across_a_teleport(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "fcd.xml"
            trace.write_text(
                '<fcd-export><timestep time="5"><vehicle id="a" x="0" y="0"/></timestep>'
                '<timestep time="6"><vehicle id="a" x="1" y="0"/></timestep>'
                '<timestep time="7"><vehicle id="a" x="900" y="0"/></timestep>'
                '<timestep time="8"><vehicle id="a" x="901" y="0"/></timestep></fcd-export>',
                encoding="utf-8",
            )
            tracks = read_fcd(trace, 5, 4, 1, 1, 0, 1)
            self.assertEqual(tracks[0]["waypoints"], [[0, 0, 0], [NS, 1, 0]])
            self.assertEqual(tracks[0]["end_ns"], 2 * NS)
