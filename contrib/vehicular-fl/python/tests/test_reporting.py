# SPDX-License-Identifier: GPL-2.0-only
import csv
import json
import tempfile
import unittest
from pathlib import Path

from vehicular_fl.reporting import report


class ReportingTests(unittest.TestCase):
    def test_missed_stages_and_accepted_updates_below_quorum(self):
        output = Path(self.enterContext(tempfile.TemporaryDirectory()))
        manifest = {
            "scenario": "test",
            "rat": "lte",
            "dataset": "fixture",
            "seed": 1,
            "pair_sha256": "pair",
            "initial_metrics": {"test_accuracy": 0.5},
            "simulation": {"rounds": 1, "duration_ns": 100},
        }
        events = []

        def emit(event, **fields):
            events.append(
                {"event": event, "round": 1, "time_ns": len(events), **fields}
            )

        emit("handover_complete", vehicle=1)
        emit("radio_link_failure", vehicle=2)
        emit("round_selected", ready=[1, 2, 3, 4, 5, 6], selected=[1, 2, 3, 4, 5])
        emit("check_in", vehicle=6)
        for vehicle in range(1, 6):
            emit("model_sent", vehicle=vehicle)
            if vehicle >= 2:
                emit("model_received", vehicle=vehicle, model_bytes=4, compute_ns=1)
            if vehicle >= 3:
                emit("update_sent", vehicle=vehicle)
            if vehicle >= 4:
                emit(
                    "update_received",
                    vehicle=vehicle,
                    model_bytes=4,
                    samples=10,
                    status="accepted" if vehicle == 5 else "invalid_update",
                )
        emit(
            "round_closed",
            selected_count=5,
            accepted=[5],
            quorum=2,
            status="skipped",
            test_accuracy=0.5,
            test_loss=1.0,
            model_sha256="initial",
        )
        (output / "events.jsonl").write_text(
            "\n".join(map(json.dumps, events)), encoding="utf-8"
        )
        (output / "flows.csv").write_text("kind\n", encoding="utf-8")
        result = report(output, manifest, 1.0)
        self.assertEqual(result["downloads_completed"], 4)
        self.assertEqual(result["uploads_started"], 3)
        self.assertEqual(result["accepted"], 1)
        self.assertEqual(result["updates_aggregated"], 0)
        stages = ["download", "compute", "upload", "validation"]
        self.assertEqual(result["missed_by_stage"], dict.fromkeys(stages, 1))
        with (output / "clients.csv").open(encoding="utf-8") as file:
            self.assertEqual(
                [r["missed_stage"] for r in csv.DictReader(file)], [*stages, "", ""]
            )
        self.assertEqual(result["radio_link_failures"], 1)
        self.assertEqual(result["handover_completed"], 1)
