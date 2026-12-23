# SPDX-License-Identifier: GPL-2.0-only
"""Set VFL_NS3_ROOT to a built ns-3 tree to test the real simulator socket."""

import json
import os
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from vehicular_fl.ipc import receive, simulate
from vehicular_fl.mobility import ns, smoke_tracks


@unittest.skipUnless(os.environ.get("VFL_NS3_ROOT"), "requires vehicular-fl-sim")
class SimulatorTests(unittest.TestCase):
    def setUp(self):
        self.repo = Path(os.environ["VFL_NS3_ROOT"]).resolve()
        self.output = Path(self.enterContext(tempfile.TemporaryDirectory()))
        preset = Path(__file__).resolve().parents[2] / "configs" / "smoke.toml"
        with preset.open("rb") as file:
            manifest = tomllib.load(file)
        simulation = manifest["simulation"]
        for key in ("start", "period", "check_in", "deadline", "duration"):
            simulation[f"{key}_ns"] = ns(simulation[key])
        manifest["sites"] = manifest["mobility"]["sites"]
        manifest["vehicles"] = smoke_tracks(simulation["duration"])
        for track in manifest["vehicles"]:
            track.update(samples=8, compute_ns=ns(0.1))
        manifest["model"] = {"bytes": 32, "schema": "fixture"}
        manifest["ipc_timeout_s"] = 1
        self.manifest = manifest

    def write_manifest(self):
        (self.output / "manifest.json").write_text(
            json.dumps(self.manifest), encoding="utf-8"
        )

    def test_stalled_partial_reply_expires(self):
        self.write_manifest()

        def stall(channel, learning):
            channel.settimeout(10)
            request, _ = receive(channel)
            self.assertEqual(request["type"], "ASSIGN")
            channel.sendall(b"\x00")
            self.assertEqual(channel.recv(1), b"")

        with (
            patch("vehicular_fl.ipc._serve", stall),
            self.assertRaisesRegex(RuntimeError, "ns-3 failed"),
        ):
            simulate(self.repo, self.output, None)
        log = (self.output / "ns3.log").read_text(encoding="utf-8")
        self.assertIn("Training IPC timeout on request 1", log)

    def test_only_collect_live_jobs_before_the_simulated_deadline(self):
        self.manifest["workers"] = 2
        self.manifest["simulation"]["rounds"] = 1
        first, second = self.manifest["vehicles"]
        first.update(end_ns=ns(2.6), compute_ns=ns(1))
        second.update(compute_ns=ns(9))
        self.write_manifest()
        operations = []

        def handle(fields, body):
            operation = fields["type"]
            operations.append(operation)
            if operation == "ASSIGN":
                return {"vehicles": [1, 2]}, bytes(32)
            if operation == "SUBMIT":
                self.assertEqual(fields["vehicle"], 1)
                self.assertEqual(body, bytes(32))
                return {}, b""
            if operation == "FINISH":
                self.assertFalse(fields["aggregate"])
                return {"model_version": 0, "test_accuracy": 0.0}, b""
            self.fail(f"unexpected operation {operation}")

        learning = Mock()
        learning.handle.side_effect = handle
        simulate(self.repo, self.output, learning)
        self.assertEqual(operations, ["ASSIGN", "SUBMIT", "FINISH"])
        with (self.output / "events.jsonl").open(encoding="utf-8") as file:
            events = list(map(json.loads, file))
        self.assertEqual(sum(e["event"] == "model_received" for e in events), 2)
        self.assertFalse(any(e["event"] == "update_sent" for e in events))
