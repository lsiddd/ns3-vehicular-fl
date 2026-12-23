# SPDX-License-Identifier: GPL-2.0-only
"""Build tabular results from the authoritative simulation events."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from .mobility import NS

RADIO_FIELDS = [
    "time_ns",
    "event",
    "vehicle",
    "imsi",
    "cell",
    "rnti",
    "target_cell",
    "rsrp_dbm",
    "sinr_db",
    "rsrq_db",
]


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def missed_stage(client: dict) -> str:
    """First uncompleted delivery stage for a selected vehicle."""
    if "model_received_ns" not in client:
        return "download"
    if "update_sent_ns" not in client:
        return "compute"
    if "update_received_ns" not in client:
        return "upload"
    return "validation"


def report(output: Path, manifest: dict, wall_s: float) -> dict:
    selected: dict[int, dict] = {}
    clients: dict[tuple[int, int], dict] = defaultdict(dict)
    rounds = []
    radio_counts = Counter()
    with (
        (output / "events.jsonl").open(encoding="utf-8") as file,
        (output / "radio.csv").open("w", newline="", encoding="utf-8") as radio_file,
    ):
        radio = csv.DictWriter(radio_file, RADIO_FIELDS, extrasaction="ignore")
        radio.writeheader()
        for line in file:
            event = json.loads(line)
            name = event["event"]
            round_id, vehicle = event.get("round", 0), event.get("vehicle", 0)
            t_ns = event["time_ns"]
            if name == "round_selected":
                selected[round_id] = event
                continue
            if name == "round_closed":
                selection = selected[round_id]
                rounds.append(
                    {
                        **event,
                        "time_s": t_ns / NS,
                        "ready_count": len(selection["ready"]),
                        "accepted_count": len(event["accepted"]),
                        "selected": json.dumps(selection["selected"]),
                        "accepted": json.dumps(event["accepted"]),
                    }
                )
                continue
            if name.startswith(("radio_", "handover_")) or name.endswith(
                "_measurement"
            ):
                radio.writerow(event)
                radio_counts[name] += 1
            if not round_id or not vehicle:
                continue
            row = clients[round_id, vehicle]
            row.update(round=round_id, vehicle=vehicle)
            if name in {"check_in", "model_sent", "model_received", "update_sent"}:
                row[f"{name}_ns"] = t_ns
            if name == "model_received":
                row["dl_model_bytes"] = event["model_bytes"]
                row["compute_ns"] = event["compute_ns"]
                row["dl_time_s"] = (t_ns - row["model_sent_ns"]) / NS
            if name == "update_received" and row.get("status") != "accepted":
                row["ul_model_bytes"] = event["model_bytes"]
                row["update_received_ns"] = t_ns
                row["samples"] = event["samples"]
                row["status"] = event["status"]
                if "update_sent_ns" in row:
                    row["ul_time_s"] = (t_ns - row["update_sent_ns"]) / NS
            if name in {"vehicle_session", "server_session"}:
                direction = "dl" if name == "vehicle_session" else "ul"
                row[f"{direction}_stream_rx_bytes"] = (
                    row.get(f"{direction}_stream_rx_bytes", 0)
                    + event["stream_rx_bytes"]
                )
                other = "ul" if direction == "dl" else "dl"
                for key in ("tcp_retransmissions", "tcp_retransmit_bytes"):
                    row[f"{other}_{key}"] = row.get(f"{other}_{key}", 0) + event[key]
                row[f"{name}_status"] = event["status"]

    missed = Counter()
    for (round_id, vehicle), row in clients.items():
        row["selected"] = vehicle in selected[round_id]["selected"]
        row.setdefault(
            "status",
            "missed"
            if row["selected"]
            else "not_selected"
            if "check_in_ns" in row
            else "no_check_in",
        )
        if row["selected"] and row["status"] != "accepted":
            row["missed_stage"] = missed_stage(row)
            missed[row["missed_stage"]] += 1
    write_csv(
        output / "rounds.csv",
        rounds,
        [
            "round",
            "time_s",
            "status",
            "model_version",
            "ready_count",
            "selected_count",
            "accepted_count",
            "quorum",
            "selected",
            "accepted",
            "test_accuracy",
            "test_loss",
            "test_examples",
            "model_sha256",
        ],
    )
    write_csv(
        output / "clients.csv",
        [value for _, value in sorted(clients.items())],
        [
            "round",
            "vehicle",
            "selected",
            "status",
            "missed_stage",
            "check_in_ns",
            "model_sent_ns",
            "model_received_ns",
            "compute_ns",
            "update_sent_ns",
            "update_received_ns",
            "samples",
            "dl_time_s",
            "ul_time_s",
            "dl_model_bytes",
            "ul_model_bytes",
            "dl_stream_rx_bytes",
            "ul_stream_rx_bytes",
            "dl_tcp_retransmissions",
            "ul_tcp_retransmissions",
            "dl_tcp_retransmit_bytes",
            "ul_tcp_retransmit_bytes",
            "vehicle_session_status",
            "server_session_status",
        ],
    )
    with (output / "flows.csv").open(newline="", encoding="utf-8") as file:
        flow_totals = defaultdict(int)
        for flow in csv.DictReader(file):
            if flow["kind"] == "fl":
                flow_totals[f"{flow['direction']}_rx_ip_bytes"] += int(
                    flow["rx_ip_bytes"]
                )
                flow_totals[f"{flow['direction']}_tx_ip_bytes"] += int(
                    flow["tx_ip_bytes"]
                )
    if len(rounds) != manifest["simulation"]["rounds"]:
        raise RuntimeError("simulation exited before all configured rounds closed")
    aggregated = [row for row in rounds if row["status"] == "aggregated"]
    summary = {
        "scenario": manifest["scenario"],
        "rat": manifest["rat"],
        "dataset": manifest["dataset"],
        "seed": manifest["seed"],
        "pair_sha256": manifest["pair_sha256"],
        "rounds": len(rounds),
        "aggregated": len(aggregated),
        "single_client_aggregations": sum(
            row["accepted_count"] == 1 for row in aggregated
        ),
        "updates_aggregated": sum(row["accepted_count"] for row in aggregated),
        "downloads_completed": sum(
            "model_received_ns" in row for row in clients.values()
        ),
        "uploads_started": sum("update_sent_ns" in row for row in clients.values()),
        "missed_by_stage": dict(missed),
        "selected": sum(row["selected_count"] for row in rounds),
        "accepted": sum(row["accepted_count"] for row in rounds),
        "initial_test_accuracy": manifest["initial_metrics"]["test_accuracy"],
        "final_test_accuracy": rounds[-1]["test_accuracy"],
        "final_test_loss": rounds[-1]["test_loss"],
        "final_checkpoint_sha256": rounds[-1]["model_sha256"],
        "handover_completed": radio_counts["handover_complete"],
        "radio_link_failures": radio_counts["radio_link_failure"],
        "simulated_s": manifest["simulation"]["duration_ns"] / NS,
        "wall_s": wall_s,
        **flow_totals,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
