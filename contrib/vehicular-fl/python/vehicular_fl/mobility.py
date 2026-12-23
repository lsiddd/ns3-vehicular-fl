# SPDX-License-Identifier: GPL-2.0-only
"""Prepare reproducible SUMO input and convert FCD to ns-3 trajectories."""

from __future__ import annotations

import math
import random
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from xml.etree import ElementTree

BOLOGNA_REVISION = "79d2e1837a9683617393c69aaf754c6bc812e3f8"
BOLOGNA_ROOT = (
    f"https://raw.githubusercontent.com/DLR-TS/sumo-scenarios/{BOLOGNA_REVISION}"
)
BOLOGNA_FILES = (
    "run.sumocfg",
    "pasubio_buslanes.net.xml",
    "pasubio.rou.xml",
    "pasubio_vtypes.add.xml",
    "pasubio_bus_stops.add.xml",
    "pasubio_busses.rou.xml",
    "pasubio_detectors.add.xml",
    "pasubio_tls.add.xml",
)
NS = 1_000_000_000


def ns(seconds: float) -> int:
    """Use integer nanoseconds in the simulator manifest."""
    return round(seconds * NS)


def fetch(url: str, destination: Path) -> None:
    """Publish a download only once it has completed."""
    if destination.is_file():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            with urllib.request.urlopen(url, timeout=45) as response:
                shutil.copyfileobj(response, file)
            file.close()
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def prepare_bologna(
    cache: Path, seed: int, start: float, duration: float, step: float
) -> Path:
    """Run the original Pasubio road network and demand with a fixed seed."""
    assets = cache / f"pasubio-{BOLOGNA_REVISION[:8]}"
    for name in BOLOGNA_FILES:
        fetch(f"{BOLOGNA_ROOT}/bologna/pasubio/{name}", assets / name)
    fetch(f"{BOLOGNA_ROOT}/LICENSE", assets / "LICENSE")
    sumo = Path(sys.executable).with_name("sumo")
    version = (
        subprocess.check_output([sumo, "--version"], text=True)
        .splitlines()[0]
        .split()[-1]
    )
    fcd = assets / f"fcd-{version}-{seed}-{ns(start)}-{ns(duration)}-{ns(step)}.xml"
    if fcd.is_file():
        return fcd
    with tempfile.TemporaryDirectory(prefix="sumo-", dir=assets) as directory:
        work = Path(directory)
        for name in BOLOGNA_FILES:
            shutil.copyfile(assets / name, work / name)
        subprocess.run(
            [
                sumo,
                "-c",
                "run.sumocfg",
                "--seed",
                str(seed),
                "--step-length",
                str(step),
                "--end",
                str(start + duration + step),
                "--device.fcd.begin",
                str(start),
                "--device.fcd.period",
                str(step),
                "--fcd-output.attributes",
                "id,x,y,speed",
                "--fcd-output",
                "trace.xml",
                "--duration-log.disable",
                "true",
            ],
            cwd=work,
            check=True,
        )
        (work / "trace.xml").replace(fcd)
        (work / "sumo_log.txt").replace(fcd.with_suffix(".sumo.log"))
    return fcd


def read_fcd(
    path: Path,
    start_s: float,
    duration_s: float,
    step_s: float,
    clients: int,
    background: int,
    seed: int,
    bounds: list[float] | None = None,
    cohort_times_s: list[float] | None = None,
) -> list[dict]:
    """Sample continuous vehicle tracks. Gaps and teleports end a track."""
    segments: dict[str, list[list[list[int | float]]]] = {}
    start, duration, step = map(ns, (start_s, duration_s, step_s))
    with path.open("rb") as source:
        nodes = ElementTree.iterparse(source, events=("start", "end"))
        _, root = next(nodes)
        if root.tag != "fcd-export":
            raise ValueError(f"{path} is not a SUMO FCD export")
        last = -1
        for event, node in nodes:
            if event != "end" or node.tag != "timestep":
                continue
            timestamp = ns(float(node.attrib["time"])) - start
            if timestamp < 0:
                root.clear()
                continue
            if timestamp >= duration:
                break
            if timestamp <= last:
                raise ValueError(
                    f"FCD timestamps must be strictly increasing in {path}"
                )
            last = timestamp
            seen = set()
            for car in node.findall("vehicle"):
                name = car.attrib["id"]
                x, y = float(car.attrib["x"]), float(car.attrib["y"])
                if name in seen or not all(map(math.isfinite, (x, y))):
                    raise ValueError(
                        f"duplicate vehicle or invalid position in {path} at {timestamp}"
                    )
                seen.add(name)
                if bounds and not (
                    bounds[0] <= x <= bounds[1] and bounds[2] <= y <= bounds[3]
                ):
                    continue
                tracks = segments.setdefault(name, [[]])
                track = tracks[-1]
                if track:
                    then, prev_x, prev_y = track[-1]
                    elapsed = timestamp - then
                    if (
                        elapsed > step * 1.5
                        or math.hypot(x - prev_x, y - prev_y) > 3 + 80 * elapsed / NS
                    ):
                        track = []
                        tracks.append(track)
                track.append([timestamp, x, y])
            root.clear()
    # Keep at most one cohort identity per original trip. The selected segment
    # is the longest continuous observation, with an earlier segment winning ties.
    tracks = [
        (source, max(options, key=len))
        for source, options in sorted(segments.items())
        if max(map(len, options)) >= 2
    ]
    if len(tracks) < clients + background:
        raise ValueError(
            f"only {len(tracks)} continuous FCD tracks, need {clients + background}"
        )
    rng = random.Random(seed)
    chosen = []
    if cohort_times_s:
        remaining = dict(tracks)
        per_round, extra = divmod(clients, len(cohort_times_s))
        for index, round_s in enumerate(cohort_times_s):
            timestamp = ns(round_s)
            present = [
                vehicle
                for vehicle, points in remaining.items()
                if points[0][0] <= timestamp < points[-1][0] + step
            ]
            available = min(per_round + (index < extra), len(present))
            for vehicle in rng.sample(present, available):
                chosen.append((vehicle, remaining.pop(vehicle)))
        tracks = list(remaining.items())
    cohort = chosen + rng.sample(tracks, clients + background - len(chosen))
    return [
        {
            "id": index,
            "source": source,
            "client": index <= clients,
            "start_ns": points[0][0],
            "end_ns": min(points[-1][0] + step, duration),
            "waypoints": points,
        }
        for index, (source, points) in enumerate(cohort, start=1)
    ]


def smoke_tracks(duration: float, outage: bool = False) -> list[dict]:
    """Two UEs, one traversing both cells during its first download."""
    stop = ns(duration)
    first_end = min(stop, ns(2.4)) if outage else stop
    return [
        {
            "id": 1,
            "source": "moving-car",
            "client": True,
            "start_ns": 0,
            "end_ns": first_end,
            "waypoints": [[0, 45, 20], [ns(4.5), 157.5, 20], [ns(8), 195, 20]],
        },
        {
            "id": 2,
            "source": "local-car",
            "client": True,
            "start_ns": 0,
            "end_ns": stop,
            "waypoints": [[0, 28, -25], [stop, 30, -25]],
        },
    ]
