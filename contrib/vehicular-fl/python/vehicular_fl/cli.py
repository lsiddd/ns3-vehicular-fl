# SPDX-License-Identifier: GPL-2.0-only
"""Prepare, run and compare packet-level vehicular FL experiments."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import re
import subprocess
import tempfile
import time
import tomllib
from pathlib import Path

import numpy as np
import torch

from .ipc import simulate
from .learning import (
    ALGORITHMS,
    DATASETS,
    CifarData,
    LearningSession,
    TrainingConfig,
    calibrate,
    partition,
)
from .mobility import BOLOGNA_REVISION, ns, prepare_bologna, read_fcd, smoke_tracks
from .reporting import report

MODULE = Path(__file__).resolve().parents[2]
REPO = MODULE.parent.parent
NR_REVISION = "1205eefe82a7d66400ac6aafddef2f94a42dcd15"


def digest_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def digest_json(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def configuration(args: argparse.Namespace) -> dict:
    with (MODULE / "configs" / f"{args.scenario}.toml").open("rb") as file:
        config = tomllib.load(file)
    if args.config:
        with args.config.open("rb") as file:
            for key, value in tomllib.load(file).items():
                if key not in config:
                    raise ValueError(f"unknown configuration section or key {key}")
                if isinstance(config[key], dict):
                    if not isinstance(value, dict):
                        raise TypeError(f"configuration section {key} must be a table")
                    unknown = (
                        value.keys()
                        - config[key].keys()
                        - (
                            {"fcd", "bounds"}
                            if key == "mobility" and args.scenario == "bologna"
                            else set()
                        )
                    )
                    if unknown:
                        raise ValueError(
                            f"unknown settings in {key}: {', '.join(sorted(unknown))}"
                        )
                    config[key].update(value)
                else:
                    config[key] = value
        if "fcd" in config["mobility"]:
            config["mobility"]["fcd"] = str(
                (args.config.parent / config["mobility"]["fcd"]).resolve()
            )
    config["scenario"] = args.scenario
    for name in ("dataset", "rat", "seed"):
        if (value := getattr(args, name)) is not None:
            config[name] = value
    if args.rounds is not None:
        config["simulation"]["rounds"] = args.rounds
    if config["rat"] not in {"lte", "nr"} or config["dataset"] not in DATASETS:
        raise ValueError("select lte or nr and cifar10 or cifar100")
    if config["algorithm"] not in ALGORITHMS:
        raise ValueError(f"unknown FL algorithm {config['algorithm']}")
    integer(config["seed"], "seed", 1, 2**31 - 1)
    simulation = config["simulation"]
    rounds = integer(simulation["rounds"], "rounds", 1, 10_000)
    mobility = config["mobility"]
    clients = integer(mobility["clients"], "clients", 1, 1000)
    integer(mobility["background"], "background", 0, 1000)
    target = integer(simulation["target"], "target", 1, clients)
    integer(simulation["quorum"], "quorum", 1, target)
    for key in ("start", "period", "check_in", "deadline", "duration"):
        bounded_number(simulation[key], key, 0, 86400)
    start, period = simulation["start"], simulation["period"]
    cutoff, check_in = simulation["deadline"], simulation["check_in"]
    if (
        not 0.101 < check_in < cutoff < period
        or start + (rounds - 1) * period + cutoff >= simulation["duration"]
    ):
        raise ValueError(
            "rounds require check-in < deadline < period and the last deadline before stop"
        )
    training = config["training"]
    integer(training["epochs"], "epochs", 1, 100)
    integer(training["batch_size"], "batch size", 1, 1024)
    integer(training["sample_limit"], "sample limit", 0, 50_000)
    bounded_number(training["learning_rate"], "learning rate", 1e-8, 10)
    bounded_number(training["alpha"], "Dirichlet alpha", 1e-4, 1000)
    if training["partition"] not in {"iid", "dirichlet"}:
        raise ValueError("partition must be iid or dirichlet")
    sites = mobility["sites"]
    if not isinstance(sites, list) or len(sites) < 2:
        raise ValueError(
            "provide at least two cell sites as x, y, z coordinates in metres"
        )
    for site in sites:
        if not isinstance(site, list) or len(site) != 3:
            raise ValueError("each cell site needs three coordinates")
        for coordinate in site:
            bounded_number(coordinate, "site coordinate", -1e6, 1e6)
    if args.scenario == "bologna":
        bounded_number(mobility["fcd_start"], "FCD start", 0, 86400)
        bounded_number(mobility["fcd_step"], "FCD step", 0.01, 5)
        bounded_number(mobility["attach_spacing"], "attach spacing", 0, 1)
        if type(mobility["stratify_by_round"]) is not bool:
            raise ValueError("stratify_by_round must be a boolean")
        if "bounds" in mobility:
            bounds = mobility["bounds"]
            if not isinstance(bounds, list) or len(bounds) != 4:
                raise ValueError(
                    "mobility bounds require [xmin, xmax, ymin, ymax] in metres"
                )
            for bound in bounds:
                bounded_number(bound, "mobility bound", -1e6, 1e6)
            if bounds[0] >= bounds[1] or bounds[2] >= bounds[3]:
                raise ValueError("mobility bounds must enclose a positive area")
    elif clients != 2 or mobility["background"]:
        raise ValueError("smoke uses two fixed vehicle tracks with no background UEs")
    network = config["network"]
    for key in ("backhaul_ms", "s1_ms", "x2_ms"):
        bounded_number(network[key], key, 0.0, 1000.0)
    for key in ("station_power_dbm", "vehicle_power_dbm"):
        bounded_number(network[key], key, -30.0, 60.0)
    for key in (
        "shadowing",
        "line_of_sight",
        "lte_eva",
        "inter_ue_spatial_consistency",
    ):
        if type(network[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    if network["nr_bandwidth_mhz"] not in {20, 30, 40, 50, 60, 70, 80, 90, 100}:
        raise ValueError("NR bandwidth must be a supported n78 bandwidth at 30 kHz SCS")
    if network["nr_channel"] not in {"ThreeGpp", "TwoRay"}:
        raise ValueError("NR channel must be ThreeGpp or TwoRay")
    pattern = network["nr_pattern"].strip("|").split("|")
    if not {"DL", "UL"}.issubset(pattern) or not set(pattern) <= {"DL", "UL", "F", "S"}:
        raise ValueError("the TDD pattern must contain DL and UL slots")
    if not re.fullmatch(r"[1-9]\d*[pB]", network["backhaul_queue"]):
        raise ValueError(
            "backhaul queue uses a positive number with p or B, such as 512p"
        )
    for rate in (network["backhaul_rate"], *config["traffic"].values()):
        if not isinstance(rate, str) or not re.fullmatch(r"\d+(\.\d+)?[kMG]?bps", rate):
            raise ValueError("use rates like 500kbps, 2Mbps or 1Gbps")
    if float(re.match(r"\d+(\.\d+)?", network["backhaul_rate"])[0]) == 0:
        raise ValueError("backhaul rate must be positive")
    return config


def integer(value: int, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}")
    return value


def bounded_number(value: float, name: str, low: float, high: float) -> None:
    if type(value) not in {int, float} or not low <= value <= high:
        raise ValueError(f"{name} must be a number from {low} to {high}")


def install_nr() -> str:
    nr = REPO / "contrib" / "nr"
    if not nr.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                "v5.2",
                "https://gitlab.com/cttc-lena/nr.git",
                nr,
            ],
            check=True,
        )
    commit = subprocess.check_output(
        ["git", "-C", nr, "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != NR_REVISION:
        raise RuntimeError(
            f"expected 5G-LENA v5.2 ({NR_REVISION}), found {commit} in {nr}"
        )
    patch = MODULE / "patches" / "5g-lena-qfi-reattach.patch"
    apply = ["git", "-C", nr, "apply"]
    applied = subprocess.run(
        [*apply, "--reverse", "--check", patch], check=False, capture_output=True
    )
    if applied.returncode:
        subprocess.run([*apply, patch], check=True)
    return commit


def fcd_path(config: dict, cache: Path) -> Path:
    mobility, simulation = config["mobility"], config["simulation"]
    if "fcd" in mobility:
        return Path(mobility["fcd"])
    return prepare_bologna(
        cache,
        config["seed"],
        mobility["fcd_start"],
        simulation["duration"],
        mobility["fcd_step"],
    )


def batch_profile(
    cache: Path,
    dataset: str,
    data: CifarData,
    training: TrainingConfig,
    batch_ms: float | None,
) -> dict:
    if batch_ms is not None:
        bounded_number(batch_ms, "milliseconds per batch", 0.001, 100_000)
        return {
            "batch_ns": round(batch_ms * 1_000_000),
            "method": "configured batch time",
        }
    profile_id = digest_json(
        [dataset, training.batch_size, torch.__version__, platform.platform()]
    )
    path = cache / f"cpu-{profile_id[:16]}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    profile = calibrate(data, training)
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=cache, encoding="utf-8", delete=False
    ) as file:
        temporary = Path(file.name)
        json.dump(profile, file)
    # Multiple simultaneous runs on a fresh cache must share the same calibration.
    try:
        path.hardlink_to(temporary)
    except FileExistsError:
        pass
    finally:
        temporary.unlink(missing_ok=True)
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(args: argparse.Namespace) -> None:
    config = configuration(args)
    if config["rat"] == "nr":
        install_nr()
    CifarData(config["dataset"], args.cache / "cifar", download=True)
    if config["scenario"] == "bologna":
        print(f"SUMO trace: {fcd_path(config, args.cache)}", flush=True)
    if not args.assets_only:
        subprocess.run(
            [REPO / "ns3", "configure", "--enable-examples", "--enable-tests"],
            cwd=REPO,
            check=True,
        )
        subprocess.run(
            [REPO / "ns3", "build", "-j", str(args.jobs), "vehicular-fl-sim"],
            cwd=REPO,
            check=True,
        )


def run(args: argparse.Namespace) -> None:
    start = time.perf_counter()
    config = configuration(args)
    config["eval_every"] = integer(args.eval_every, "eval-every", 0, 10_000)
    config["ipc_timeout_s"] = integer(args.ipc_timeout, "ipc-timeout", 1, 86400)
    seed, scenario = config["seed"], config["scenario"]
    simulation, mobility, training_fields = (
        config["simulation"],
        config["mobility"],
        config["training"],
    )
    if args.outage and scenario != "smoke":
        raise ValueError("the controlled departure is available in the smoke scenario")
    if scenario == "bologna":
        fcd = fcd_path(config, args.cache)
        tracks = read_fcd(
            fcd,
            mobility["fcd_start"],
            simulation["duration"],
            mobility["fcd_step"],
            mobility["clients"],
            mobility["background"],
            seed,
            mobility.get("bounds"),
            [
                simulation["start"] + i * simulation["period"]
                for i in range(simulation["rounds"])
            ]
            if mobility["stratify_by_round"]
            else None,
        )
        simultaneous: dict[int, int] = {}
        for track in tracks:
            enter = track["start_ns"]
            index = simultaneous.get(enter, 0)
            track["attach_ns"] = enter + index * ns(mobility["attach_spacing"])
            simultaneous[enter] = index + 1
        trace = {
            "sha256": digest_file(fcd),
            "source": str(fcd),
            "revision": BOLOGNA_REVISION if "fcd" not in mobility else None,
        }
    else:
        tracks = smoke_tracks(simulation["duration"], args.outage)
        trace = {
            "source": "two-cell trajectory fixture",
            "controlled_departure": args.outage,
        }
    config["sites"] = mobility["sites"]
    config["trace"] = trace
    config["vehicles"] = tracks
    config["simulation"].update(
        {
            f"{key}_ns": ns(simulation[key])
            for key in ("start", "period", "check_in", "deadline", "duration")
        }
    )
    config["network"]["lte_fading_trace"] = str(
        REPO / "src" / "lte" / "model" / "fading-traces" / "fading_trace_EVA_60kmph.fad"
    )
    config["radio_profile"] = (
        {
            "band": 1,
            "duplex": "FDD",
            "dl_mhz": 2140,
            "ul_mhz": 1950,
            "bandwidth_mhz_per_direction": 20,
            "srs_period_ms": 80,
            "rrc_setup_timeout_ms": 2000,
            "core": "LTE EPC",
        }
        if config["rat"] == "lte"
        else {
            "band": "n78",
            "duplex": "TDD",
            "center_mhz": 3500,
            "bandwidth_mhz": config["network"]["nr_bandwidth_mhz"],
            "scs_khz": 30,
            "pattern": config["network"]["nr_pattern"],
            "channel": config["network"]["nr_channel"],
            "antenna_elements_per_gnb": 4
            if config["network"]["nr_channel"] == "TwoRay"
            else 16,
            "srs_scheduling": config["network"]["nr_channel"] != "TwoRay",
            "reverse_handover_guard_s": 0 if config["network"]["line_of_sight"] else 3,
            "core": "5G-LENA built-in EPC",
        }
    )
    data = CifarData(config["dataset"], args.cache / "cifar")
    training = TrainingConfig(
        training_fields["epochs"],
        training_fields["batch_size"],
        training_fields["learning_rate"],
    )
    partitions = partition(
        data.train_labels,
        [row["id"] for row in tracks if row["client"]],
        seed,
        training_fields["partition"],
        training_fields["alpha"],
        training_fields["sample_limit"],
    )
    profile = batch_profile(
        args.cache, config["dataset"], data, training, args.ms_per_batch
    )
    factors = np.random.default_rng(np.random.SeedSequence([seed, 4]))
    for row in tracks:
        if row["client"]:
            indices = partitions[row["id"]]
            factor = float(factors.choice([0.65, 1.0, 1.6]))
            batches = math.ceil(len(indices) / training.batch_size) * training.epochs
            row.update(
                samples=len(indices),
                compute_factor=factor,
                compute_ns=round(batches * profile["batch_ns"] * factor),
                indices_sha256=hashlib.sha256(
                    indices.astype("<i8").tobytes()
                ).hexdigest(),
            )
    config["compute_calibration"] = profile
    dataset_dir = Path(data.train.root) / data.train.base_folder
    config["dataset_sha256"] = {
        name: digest_file(dataset_dir / name)
        for name, _ in data.train.train_list + data.train.test_list
    }
    config["versions"] = {
        "ns3": (REPO / "VERSION").read_text(encoding="utf-8").strip(),
        "nr": NR_REVISION if config["rat"] == "nr" else None,
        "python": platform.python_version(),
        **{
            name: importlib.metadata.version(name)
            for name in ("torch", "torchvision", "eclipse-sumo", "numpy")
        },
    }

    if args.output:
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)
    else:
        runs = MODULE / "runs"
        runs.mkdir(exist_ok=True)
        prefix = f"{scenario}-{config['dataset']}-{config['rat']}-"
        output = Path(tempfile.mkdtemp(prefix=prefix, dir=runs)).resolve()
    print(f"Output: {output}", flush=True)
    np.savez_compressed(
        output / "partitions.npz",
        **{str(vehicle): indices for vehicle, indices in partitions.items()},
    )
    learning = LearningSession(
        data,
        training,
        partitions,
        config["algorithm"],
        seed,
        output,
        rounds=simulation["rounds"],
        eval_every=config["eval_every"],
    )
    config["initial_metrics"] = learning.metrics
    config["model"] = {
        "bytes": learning.layout.size,
        "schema": learning.layout.digest,
        "tensors": learning.layout.fields,
        "initial_sha256": hashlib.sha256(learning.global_model).hexdigest(),
    }
    paired = {
        key: config[key]
        for key in (
            "scenario",
            "dataset",
            "dataset_sha256",
            "algorithm",
            "seed",
            "simulation",
            "vehicles",
            "sites",
            "traffic",
            "training",
            "model",
        )
    }
    paired["network"] = {
        key: value
        for key, value in config["network"].items()
        if key != "lte_fading_trace"
    }
    config["pair_sha256"] = digest_json(paired)
    write_json(output / "manifest.json", config)
    setup = time.perf_counter() - start
    elapsed = simulate(REPO, output, learning)
    reporting_start = time.perf_counter()
    summary = report(output, config, elapsed)
    end = time.perf_counter()
    write_json(
        output / "performance.json",
        {
            "total_wall_s": end - start,
            "setup_wall_s": setup,
            "simulation_wall_s": elapsed,
            "reporting_wall_s": end - reporting_start,
            "learning_operations": learning.timings.snapshot(),
        },
    )
    print(
        f"{summary['aggregated']}/{summary['rounds']} rounds aggregated | "
        f"{summary['accepted']}/{summary['selected']} updates arrived | {elapsed:.2f} s wall time"
    )


def compare(args: argparse.Namespace) -> None:
    runs = [
        json.loads((path / "summary.json").read_text(encoding="utf-8"))
        for path in args.runs
    ]
    if len({run["pair_sha256"] for run in runs}) != 1:
        raise ValueError(
            "runs differ in trajectories, data, training, timing or offered load"
        )
    if args.json:
        print(json.dumps(runs, indent=2))
        return
    print(
        f"{'RAT':<5} {'Rounds':>8} {'Updates':>8} {'Accuracy':>10} {'HO':>5} {'DL MiB':>10} {'UL MiB':>10}"
    )
    for result in runs:
        rounds = f"{result['aggregated']}/{result['rounds']}"
        updates = f"{result['accepted']}/{result['selected']}"
        print(
            f"{result['rat']:<5} {rounds:>8} {updates:>8} {result['final_test_accuracy']:>10.2%} "
            f"{result['handover_completed']:>5} {result.get('dl_rx_ip_bytes', 0) / 2**20:>10.2f} "
            f"{result.get('ul_rx_ip_bytes', 0) / 2**20:>10.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(prog="vehicular-fl", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, action, description in (
        ("prepare", prepare, "fetch pinned dependencies and build the scenario"),
        ("run", run, "simulate a complete experiment"),
    ):
        command = commands.add_parser(name, help=description)
        command.set_defaults(action=action)
        command.add_argument(
            "--scenario", choices=["smoke", "bologna"], default="smoke"
        )
        command.add_argument("--dataset", choices=sorted(DATASETS))
        command.add_argument("--rat", choices=["lte", "nr"])
        command.add_argument("--seed", type=int)
        command.add_argument("--rounds", type=int)
        command.add_argument(
            "--config", type=Path, help="TOML overrides for the scenario preset"
        )
        command.add_argument("--cache", type=Path, default=MODULE / ".cache")
        if name == "prepare":
            command.add_argument("--jobs", type=int, default=4)
            command.add_argument("--assets-only", action="store_true")
        else:
            command.add_argument(
                "--ipc-timeout",
                type=int,
                default=600,
                help="wall-clock seconds per training request and reply (default 600)",
            )
            command.add_argument(
                "--eval-every",
                type=int,
                default=1,
                help="evaluate every N model versions (0 for initial and final only)",
            )
            command.add_argument(
                "--output", type=Path, help="new directory for run artifacts"
            )
            command.add_argument(
                "--ms-per-batch", type=float, help="use an external compute calibration"
            )
            command.add_argument(
                "--outage", action="store_true", help="depart during the first download"
            )
    comparison = commands.add_parser("compare", help="summarize matched runs")
    comparison.set_defaults(action=compare)
    comparison.add_argument("runs", nargs=2, type=Path)
    comparison.add_argument("--json", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        args.action(args)
    except (
        ValueError,
        TypeError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as error:
        parser.exit(1, f"vehicular-fl: {error}\n")
