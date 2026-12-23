# SPDX-License-Identifier: GPL-2.0-only
"""Identify the source tree and inputs shared by paired LTE and NR runs."""

import hashlib
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path


def digest_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def digest_json(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def revision(directory: Path) -> str | None:
    """Avoid attributing a parent repository's HEAD to a vendored module."""
    if not (directory / ".git").exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "-C", directory, "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def versions(repo: Path) -> dict:
    return {
        "ns3": (repo / "VERSION").read_text(encoding="utf-8").strip(),
        "nr": revision(repo / "contrib" / "nr"),
        "python": platform.python_version(),
        **{
            name: importlib.metadata.version(name)
            for name in ("torch", "torchvision", "eclipse-sumo", "numpy")
        },
    }


def source_digests(repo: Path) -> dict[str, str]:
    """Fingerprint local changes too, including the patched 5G-LENA checkout."""
    result = {}
    for module, folders in (
        (
            "contrib/vehicular-fl",
            ("model", "examples", "python/vehicular_fl", "patches"),
        ),
        ("src/lte", ("model", "helper")),
        ("contrib/nr", ("model", "helper")),
    ):
        root = repo / module
        if not root.is_dir():
            continue
        files = {
            path.relative_to(root).as_posix(): digest_file(path)
            for folder in folders
            for path in (root / folder).rglob("*")
            if path.suffix in {".cc", ".h", ".py", ".patch"} and path.is_file()
        }
        result[module] = digest_json(files)
    return result


def pair_digest(config: dict) -> str:
    """Exclude the selected radio, absolute paths and host scheduling options."""
    paired = {
        key: config[key]
        for key in (
            "source_sha256",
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
    # The NR source digest also covers exported copies without Git metadata.
    paired["versions"] = {k: v for k, v in config["versions"].items() if k != "nr"}
    paired["network"] = {
        key: value
        for key, value in config["network"].items()
        if key != "lte_fading_trace"
    }
    return digest_json(paired)
