# SPDX-License-Identifier: GPL-2.0-only
"""Resolve and validate experiment presets independently of the CLI."""

import re
import tomllib
from pathlib import Path

from .learning import ALGORITHMS, DATASETS

MODULE = Path(__file__).resolve().parents[2]


def load_config(
    scenario: str,
    overrides: Path | None = None,
    *,
    dataset: str | None = None,
    rat: str | None = None,
    seed: int | None = None,
    rounds: int | None = None,
) -> dict:
    """Resolve a preset, TOML overrides and explicit command-line values in order."""
    if scenario not in {"smoke", "bologna"}:
        raise ValueError(f"unknown scenario {scenario}")
    with (MODULE / "configs" / f"{scenario}.toml").open("rb") as file:
        config = tomllib.load(file)
    if overrides:
        with overrides.open("rb") as file:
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
                            if key == "mobility" and scenario == "bologna"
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
                (overrides.parent / config["mobility"]["fcd"]).resolve()
            )
    config["scenario"] = scenario
    for name, value in (("dataset", dataset), ("rat", rat), ("seed", seed)):
        if value is not None:
            config[name] = value
    if rounds is not None:
        config["simulation"]["rounds"] = rounds
    if config["rat"] not in {"lte", "nr"} or config["dataset"] not in DATASETS:
        raise ValueError("select lte or nr and cifar10 or cifar100")
    if config["algorithm"] not in ALGORITHMS:
        raise ValueError(f"unknown FL algorithm {config['algorithm']}")
    integer(config["seed"], "seed", 1, 2**31 - 1)
    validate_mobility(config["mobility"], scenario)
    validate_simulation(config["simulation"], config["mobility"]["clients"])
    validate_training(config["training"])
    validate_network(config["network"], config["traffic"])
    return config


def validate_simulation(simulation: dict, clients: int) -> None:
    rounds = integer(simulation["rounds"], "rounds", 1, 10_000)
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


def validate_training(training: dict) -> None:
    integer(training["epochs"], "epochs", 1, 100)
    integer(training["batch_size"], "batch size", 1, 1024)
    integer(training["sample_limit"], "sample limit", 0, 50_000)
    bounded_number(training["learning_rate"], "learning rate", 1e-8, 10)
    bounded_number(training["alpha"], "Dirichlet alpha", 1e-4, 1000)
    if training["partition"] not in {"iid", "dirichlet"}:
        raise ValueError("partition must be iid or dirichlet")


def validate_mobility(mobility: dict, scenario: str) -> None:
    clients = integer(mobility["clients"], "clients", 1, 1000)
    integer(mobility["background"], "background", 0, 1000)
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
    if scenario == "bologna":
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


def validate_network(network: dict, traffic: dict) -> None:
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
    if not isinstance(network["nr_pattern"], str):
        raise TypeError("the TDD pattern must be a string")
    pattern = network["nr_pattern"].strip("|").split("|")
    if not {"DL", "UL"}.issubset(pattern) or not set(pattern) <= {"DL", "UL", "F", "S"}:
        raise ValueError("the TDD pattern must contain DL and UL slots")
    if not re.fullmatch(r"[1-9]\d*[pB]", network["backhaul_queue"]):
        raise ValueError(
            "backhaul queue uses a positive number with p or B, such as 512p"
        )
    for rate in (network["backhaul_rate"], *traffic.values()):
        if not isinstance(rate, str) or not re.fullmatch(r"\d+(\.\d+)?[kMG]?bps", rate):
            raise ValueError("use rates like 500kbps, 2Mbps or 1Gbps")
    if float(re.match(r"\d+(\.\d+)?", network["backhaul_rate"])[0]) == 0:
        raise ValueError("backhaul rate must be positive")


def integer(value: int, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}")
    return value


def bounded_number(value: float, name: str, low: float, high: float) -> None:
    if type(value) not in {int, float} or not low <= value <= high:
        raise ValueError(f"{name} must be a number from {low} to {high}")
