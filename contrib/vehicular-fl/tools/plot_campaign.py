# SPDX-FileCopyrightText: 2026 Lucas Pacheco
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Generate a standalone scientific figure gallery for completed vehicular FL runs."""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from html import escape
from pathlib import Path
from urllib.parse import quote
from xml.etree import ElementTree as ET

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
from torchvision.datasets import CIFAR10, CIFAR100

matplotlib.use("Agg")

MODULE = Path(__file__).resolve().parents[1]
NS = 1e9
MIB = 2**20
COLORS = {"lte": "#16689b", "nr": "#b54b27"}
DATASETS = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}
OUTCOMES = {
    "Recebido": "#197965",
    "Download incompleto": "#d79337",
    "Sem início de upload": "#8863a0",
    "Upload sem aceite": "#bd4c48",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titleweight": "semibold",
        "axes.labelcolor": "#263343",
        "axes.edgecolor": "#a5b1bb",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#dce3e9",
        "grid.linewidth": 0.65,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "figure.titleweight": "bold",
        "svg.fonttype": "none",
    }
)


def rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def number(row, key):
    value = row.get(key)
    return float(value) if value not in (None, "") else np.nan


@dataclass
class Run:
    path: Path
    manifest: dict
    summary: dict
    rounds: list[dict]
    clients: list[dict]
    radio: list[dict]
    flows: list[dict]
    events: list[dict]

    @classmethod
    def load(cls, path):
        with (path / "events.jsonl").open(encoding="utf-8") as file:
            events = [json.loads(line) for line in file]
        return cls(
            path,
            json.loads((path / "manifest.json").read_text()),
            json.loads((path / "summary.json").read_text()),
            rows(path / "rounds.csv"),
            rows(path / "clients.csv"),
            rows(path / "radio.csv"),
            rows(path / "flows.csv"),
            events,
        )

    @property
    def rat(self):
        return self.manifest["rat"]

    @property
    def dataset(self):
        return self.manifest["dataset"]

    @property
    def label(self):
        return f"{DATASETS[self.dataset]} · {self.rat.upper()}"

    @property
    def color(self):
        return COLORS[self.rat]


def road_geometry(net):
    root = ET.parse(net).getroot()
    lines = []
    for edge in root.findall("edge"):
        if edge.get("function") == "internal":
            continue
        lane = edge.find("lane")
        if lane is not None and lane.get("shape"):
            lines.append(
                [
                    list(map(float, point.split(",")[:2]))
                    for point in lane.attrib["shape"].split()
                ]
            )
    extent = list(map(float, root.find("location").attrib["convBoundary"].split(",")))
    return lines, extent


def sumo_metrics(fcd, manifest, extent):
    start = manifest["mobility"]["fcd_start"]
    duration = manifest["simulation"]["duration"]
    tracks = {track["source"]: track for track in manifest["vehicles"]}
    bounds = manifest["mobility"].get(
        "bounds", [extent[0], extent[2], extent[1], extent[3]]
    )
    xbins = np.linspace(extent[0], extent[2], 130)
    ybins = np.linspace(extent[1], extent[3], 95)
    density = np.zeros((len(xbins) - 1, len(ybins) - 1))
    speed_bins = np.arange(0, 161, 1)
    speed_all = np.zeros(len(speed_bins) - 1)
    speed_fl = np.zeros_like(speed_all)
    timeline, totals, sector, speed_median = [], [], [], []
    unique = set()

    with fcd.open("rb") as source:
        nodes = ET.iterparse(source, events=("start", "end"))
        _, root = next(nodes)
        for kind, node in nodes:
            if kind != "end" or node.tag != "timestep":
                continue
            timestamp = float(node.attrib["time"]) - start
            if timestamp >= duration:
                break
            if timestamp < 0:
                root.clear()
                continue
            observations = []
            selected_speeds = []
            for vehicle in node.findall("vehicle"):
                v = vehicle.attrib
                x, y, speed = float(v["x"]), float(v["y"]), float(v["speed"]) * 3.6
                observations.append((x, y, speed))
                unique.add(v["id"])
                selected = tracks.get(v["id"])
                if (
                    selected
                    and selected["client"]
                    and selected["start_ns"] <= timestamp * NS < selected["end_ns"]
                ):
                    selected_speeds.append(speed)
            points = np.array(observations, dtype=float).reshape(-1, 3)
            x, y, speeds = points.T
            inside = (
                (bounds[0] <= x)
                & (x <= bounds[1])
                & (bounds[2] <= y)
                & (y <= bounds[3])
            )
            density += np.histogram2d(x, y, bins=(xbins, ybins))[0]
            speed_all += np.histogram(np.minimum(speeds, speed_bins[-1]), speed_bins)[0]
            speed_fl += np.histogram(
                np.minimum(selected_speeds, speed_bins[-1]), speed_bins
            )[0]
            timeline.append(timestamp)
            totals.append(len(points))
            sector.append(int(inside.sum()))
            speed_median.append(np.median(speeds[inside]) if inside.any() else np.nan)
            root.clear()
    return {
        "time": np.asarray(timeline),
        "totals": np.asarray(totals),
        "sector": np.asarray(sector),
        "speed_median": np.asarray(speed_median),
        "density": density,
        "xbins": xbins,
        "ybins": ybins,
        "speed_bins": speed_bins,
        "speed_all": speed_all,
        "speed_fl": speed_fl,
        "unique": len(unique),
    }


def new_figure(title, nrows, ncols, size):
    fig, axes = plt.subplots(
        nrows, ncols, figsize=size, squeeze=False, layout="constrained"
    )
    fig.suptitle(title, fontsize=17)
    return fig, axes


def time_axis(ax, minutes):
    ax.set(xlabel="Tempo simulado (min)", xlim=(0, minutes))


def map_axis(ax, lines, manifest, full_extent=None, *, show_site_labels=True):
    ax.add_collection(LineCollection(lines, colors="#c3cdd5", linewidths=0.7, zorder=1))
    bounds = manifest["mobility"].get("bounds")
    if full_extent is not None:
        ax.set(
            xlim=(full_extent[0], full_extent[2]), ylim=(full_extent[1], full_extent[3])
        )
        if bounds:
            ax.add_patch(
                Rectangle(
                    (bounds[0], bounds[2]),
                    bounds[1] - bounds[0],
                    bounds[3] - bounds[2],
                    fill=False,
                    edgecolor="#325d74",
                    linestyle="--",
                    linewidth=1.3,
                    zorder=4,
                )
            )
    elif bounds:
        ax.set(
            xlim=(bounds[0] - 30, bounds[1] + 30), ylim=(bounds[2] - 30, bounds[3] + 30)
        )
    else:
        ax.autoscale_view()
    sites = np.asarray(manifest["sites"])
    ax.scatter(
        sites[:, 0],
        sites[:, 1],
        marker="^",
        color="#1c2938",
        s=95,
        edgecolors="white",
        linewidths=0.8,
        zorder=6,
    )
    if show_site_labels:
        for index, (x, y, _) in enumerate(sites, 1):
            ax.annotate(
                f"Célula {index}",
                (x, y),
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=9,
                color="#1c2938",
                zorder=7,
            )
    ax.set(xlabel="X local (m)", ylabel="Y local (m)", aspect="equal")
    ax.grid(False)


def draw_scenario(manifest, streets, extent, mobility, minutes):
    fig, ax = new_figure(
        "Bologna–Pasubio · implantação celular e malha viária", 1, 2, (13.5, 5.9)
    )
    context, selected = ax[0]
    mesh = context.pcolormesh(
        mobility["xbins"],
        mobility["ybins"],
        np.ma.masked_equal(mobility["density"].T, 0),
        cmap="YlGnBu",
        norm=LogNorm(vmin=1),
        alpha=0.85,
        shading="auto",
        zorder=2,
    )
    map_axis(context, streets, manifest, extent, show_site_labels=False)
    context.set_title("Densidade de observações no SUMO")
    fig.colorbar(mesh, ax=context, label="Registros de posição por célula do mapa")

    map_axis(selected, streets, manifest)
    for track in manifest["vehicles"]:
        if not track["client"]:
            p = np.asarray(track["waypoints"])
            selected.plot(
                p[:, 1], p[:, 2], color="#9b9394", linestyle=":", linewidth=1, alpha=0.8
            )
    vehicles = [v for v in manifest["vehicles"] if v["client"]]
    paths = [np.asarray(v["waypoints"])[:, 1:] for v in vehicles]
    line = LineCollection(
        paths,
        cmap="viridis",
        norm=Normalize(0, minutes),
        linewidths=1.9,
        alpha=0.78,
        zorder=4,
    )
    line.set_array(np.asarray([v["start_ns"] / NS / 60 for v in vehicles]))
    selected.add_collection(line)
    selected.set_title("Setor celular e trajetórias equipadas")
    fig.colorbar(line, ax=selected, label="Entrada dos clientes FL (min)")
    selected.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="^",
                linestyle="none",
                color="#1c2938",
                label="Sítio LTE / NR",
            ),
            Line2D([], [], linestyle=":", color="#9b9394", label="Veículo de fundo"),
        ],
        loc="lower right",
        fontsize=9,
    )
    return fig


def draw_mobility(manifest, mobility, minutes):
    fig, ax = new_figure(
        "Mobilidade · fluxo, disponibilidade e velocidade", 2, 2, (12.6, 7.2)
    )
    t = mobility["time"] / 60
    ax[0, 0].plot(t, mobility["totals"], color="#115f8b", label="Malha completa")
    ax[0, 0].plot(t, mobility["sector"], color="#8a642c", label="Setor celular")
    ax[0, 0].set_title("Veículos em circulação no SUMO")
    ax[0, 0].set_ylabel("Veículos")
    ax[0, 0].legend()
    time_axis(ax[0, 0], minutes)

    axis = ax[0, 1]
    for client, color, label in (
        (True, "#225b77", "Clientes FL"),
        (False, "#ac6b49", "Fundo UDP"),
    ):
        tracks = [item for item in manifest["vehicles"] if item["client"] == client]
        active = np.zeros(len(t))
        for track in tracks:
            active += (track["start_ns"] / NS <= mobility["time"]) & (
                mobility["time"] < track["end_ns"] / NS
            )
        axis.step(t, active, where="post", color=color, linewidth=1.5, label=label)
    sim = manifest["simulation"]
    for round_id in range(sim["rounds"]):
        axis.axvline(
            (sim["start"] + sim["period"] * round_id) / 60,
            linewidth=0.7,
            linestyle=":",
            color="#8d99a4",
            zorder=0,
        )
    axis.legend(loc="upper left")
    axis.set_title("Presença dos veículos equipados")
    axis.set_ylabel("Veículos")
    time_axis(axis, minutes)

    for key, color, label in (
        ("speed_all", "#115f8b", "SUMO completo"),
        ("speed_fl", "#197965", "Clientes FL"),
    ):
        hist = mobility[key]
        if hist.sum():
            ax[1, 0].step(
                mobility["speed_bins"][1:],
                hist.cumsum() / hist.sum(),
                where="post",
                color=color,
                linewidth=1.8,
                label=label,
            )
    ax[1, 0].set(
        title="Distribuição de velocidades",
        xlabel="Velocidade (km/h)",
        ylabel="Fração das observações",
        xlim=(0, 85),
    )
    ax[1, 0].yaxis.set_major_formatter(PercentFormatter(1))
    ax[1, 0].legend()

    ax[1, 1].plot(
        t,
        mobility["speed_median"],
        color="#95b6bd",
        linewidth=0.7,
        label="Mediana por amostra",
    )
    bins = np.unique((mobility["time"] // 60).astype(int))
    middle = [
        np.nanmedian(mobility["speed_median"][mobility["time"] // 60 == b])
        for b in bins
    ]
    ax[1, 1].plot(
        bins + 0.5, middle, color="#225b77", linewidth=2, label="Mediana por minuto"
    )
    ax[1, 1].set(title="Velocidade típica no setor", ylabel="Velocidade (km/h)")
    time_axis(ax[1, 1], minutes)
    ax[1, 1].legend(fontsize=9)
    return fig


def draw_learning(runs, datasets, minutes):
    fig, axes = new_figure(
        "Aprendizado federado · desempenho do modelo global",
        2,
        len(datasets),
        (12.2, 7.0),
    )
    for column, dataset in enumerate(datasets):
        for run in (r for r in runs if r.dataset == dataset):
            x = [0.0, *[number(r, "time_s") / 60 for r in run.rounds], minutes]
            for idx, key in enumerate(("test_accuracy", "test_loss")):
                y = [
                    run.manifest["initial_metrics"][key],
                    *[number(r, key) for r in run.rounds],
                ]
                axes[idx, column].step(
                    x,
                    [*y, y[-1]],
                    where="post",
                    color=run.color,
                    linewidth=2,
                    label=run.rat.upper(),
                    linestyle="-" if run.rat == "lte" else "--",
                )
                axes[idx, column].scatter(
                    x[1:-1], y[1:], color=run.color, s=19, zorder=3
                )
        for idx, label in enumerate(("Acurácia no teste", "Entropia cruzada")):
            axis = axes[idx, column]
            axis.set(title=f"{DATASETS[dataset]} · {label.lower()}", ylabel=label)
            time_axis(axis, minutes)
            axis.legend()
        axes[0, column].yaxis.set_major_formatter(PercentFormatter(1))
    return fig


def outcome(client):
    if client["status"] == "accepted":
        return "Recebido"
    if not client["model_received_ns"]:
        return "Download incompleto"
    if not client["update_sent_ns"]:
        return "Sem início de upload"
    return "Upload sem aceite"


def draw_rounds(runs, datasets):
    fig, axes = new_figure(
        "Participação e entregas por rodada",
        len(datasets),
        2,
        (12.4, 3.2 * len(datasets) + 0.6),
    )
    for i, dataset in enumerate(datasets):
        for j, rat in enumerate(("lte", "nr")):
            axis = axes[i, j]
            run = next((r for r in runs if r.dataset == dataset and r.rat == rat), None)
            if run is None:
                axis.set_visible(False)
                continue
            rounds = np.array([int(row["round"]) for row in run.rounds])
            bottom = np.zeros(len(rounds))
            for status, color in OUTCOMES.items():
                count = [
                    sum(
                        int(c["round"]) == r
                        and c["selected"] == "True"
                        and outcome(c) == status
                        for c in run.clients
                    )
                    for r in rounds
                ]
                axis.bar(
                    rounds, count, bottom=bottom, width=0.62, color=color, label=status
                )
                bottom += count
            axis.plot(
                rounds,
                [number(row, "ready_count") for row in run.rounds],
                marker="o",
                markersize=3.5,
                linewidth=1.25,
                color="#263943",
                label="Inscritos",
            )
            axis.set(title=run.label, xlabel="Rodada", ylabel="Veículos", xticks=rounds)
            axis.set_ylim(bottom=0)
    handles, labels = next(
        a for a in axes.flat if a.get_visible()
    ).get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=9)
    return fig


def ecdf(axis, values, run):
    ordered = np.sort(np.asarray(values, dtype=float))
    ordered = ordered[np.isfinite(ordered)]
    if ordered.size:
        axis.step(
            np.r_[ordered[0], ordered],
            np.arange(len(ordered) + 1) / len(ordered),
            where="post",
            color=run.color,
            label=f"{run.rat.upper()} · n={len(ordered)}",
            linewidth=1.8,
            linestyle="-" if run.rat == "lte" else "--",
        )


def decorate_ecdf(axis, label):
    axis.set(xlabel=label, ylim=(0, 1.04), ylabel="Probabilidade acumulada")
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    if axis.lines:
        axis.legend(fontsize=9)
    else:
        axis.text(
            0.5,
            0.52,
            "Sem observações neste ensaio",
            transform=axis.transAxes,
            ha="center",
        )


def draw_delays(runs, datasets):
    fig, axes = new_figure(
        "Latência das transferências e tempo simulado de treino",
        len(datasets),
        3,
        (14.2, 3.35 * len(datasets) + 0.6),
    )
    fields = (
        ("dl_time_s", "Download concluído"),
        ("compute_ns", "Treino com upload iniciado"),
        ("ul_time_s", "Upload concluído"),
    )
    for i, dataset in enumerate(datasets):
        for j, (key, title) in enumerate(fields):
            axis = axes[i, j]
            for run in (r for r in runs if r.dataset == dataset):
                data = [
                    number(r, key)
                    for r in run.clients
                    if key != "compute_ns" or r["update_sent_ns"]
                ]
                ecdf(axis, np.asarray(data) / (NS if key == "compute_ns" else 1), run)
            axis.set_title(f"{DATASETS[dataset]} · {title}")
            decorate_ecdf(axis, "Duração (s)")
    return fig


def transfer_rates(run, direction):
    for row in run.clients:
        seconds = number(row, f"{direction}_time_s")
        payload = number(row, f"{direction}_model_bytes")
        if seconds > 0 and payload > 0:
            yield payload * 8 / seconds / 1e6


def draw_goodput(runs, datasets):
    fig, axes = new_figure(
        "Vazão útil dos pesos entregues",
        len(datasets),
        2,
        (11.8, 3.3 * len(datasets) + 0.6),
    )
    for i, dataset in enumerate(datasets):
        for j, (direction, title) in enumerate((("dl", "Downlink"), ("ul", "Uplink"))):
            axis = axes[i, j]
            for run in (r for r in runs if r.dataset == dataset):
                ecdf(axis, list(transfer_rates(run, direction)), run)
            axis.set_title(f"{DATASETS[dataset]} · {title}")
            decorate_ecdf(axis, "Vazão útil (Mbit/s)")
    return fig


def draw_traffic(runs, datasets, minutes):
    fig, axes = new_figure(
        "Comunicação · volume de modelos e tráfego IP", 2, len(datasets), (12.5, 7.6)
    )
    for i, dataset in enumerate(datasets):
        pair = [run for run in runs if run.dataset == dataset]
        for run in pair:
            for name, direction, style in (
                ("model_received", "DL", "-"),
                ("update_received", "UL", "--"),
            ):
                deliveries = [e for e in run.events if e["event"] == name]
                x = [0.0, *[e["time_ns"] / NS / 60 for e in deliveries], minutes]
                total = np.cumsum([0, *[e["model_bytes"] for e in deliveries]])
                axes[0, i].step(
                    x,
                    np.r_[total, total[-1]] / MIB,
                    where="post",
                    color=run.color,
                    linestyle=style,
                    linewidth=1.8,
                    label=f"{run.rat.upper()} {direction}",
                )
        axes[0, i].set(
            title=f"{DATASETS[dataset]} · tensores completos",
            ylabel="Volume acumulado (MiB)",
        )
        time_axis(axes[0, i], minutes)
        axes[0, i].legend(ncol=2, fontsize=9)
        x = np.arange(2)
        width = 0.30
        for j, run in enumerate(pair):
            tx = [
                sum(
                    number(r, "tx_ip_bytes")
                    for r in run.flows
                    if r["kind"] == "fl" and r["direction"] == d
                )
                / MIB
                for d in ("dl", "ul")
            ]
            rx = [
                sum(
                    number(r, "rx_ip_bytes")
                    for r in run.flows
                    if r["kind"] == "fl" and r["direction"] == d
                )
                / MIB
                for d in ("dl", "ul")
            ]
            pos = x + (j - (len(pair) - 1) / 2) * width
            axes[1, i].bar(
                pos,
                tx,
                width=width * 0.92,
                color=run.color,
                alpha=0.25,
                label=f"{run.rat.upper()} enviado",
            )
            axes[1, i].bar(
                pos,
                rx,
                width=width * 0.54,
                color=run.color,
                label=f"{run.rat.upper()} recebido",
            )
        axes[1, i].set(
            title=f"{DATASETS[dataset]} · bytes IP de FL",
            ylabel="Volume (MiB)",
            xticks=x,
            xticklabels=["Downlink", "Uplink"],
        )
        axes[1, i].legend(ncol=2, fontsize=9)
    return fig


def draw_network_overview(runs):
    fig, axes = new_figure(
        "Transporte · retransmissões, carga de fundo e atraso IP", 1, 3, (14.3, 4.8)
    )
    positions = np.arange(len(runs))
    labels = [run.label.replace(" · ", "\n") for run in runs]
    bottom = np.zeros(len(runs))
    for direction, color in (("dl", "#1d789d"), ("ul", "#b96234")):
        retries = [
            sum(
                number(c, f"{direction}_tcp_retransmissions")
                for c in r.clients
                if c[f"{direction}_tcp_retransmissions"]
            )
            for r in runs
        ]
        axes[0, 0].bar(
            positions, retries, bottom=bottom, color=color, label=direction.upper()
        )
        bottom += retries
    axes[0, 0].set(title="Retransmissões TCP", ylabel="Segmentos")
    for index, (kind, label, color) in enumerate(
        (("fl", "FL", "#284d63"), ("background", "Fundo UDP", "#87aeb1"))
    ):
        rx = [
            sum(number(f, "rx_ip_bytes") for f in r.flows if f["kind"] == kind) / MIB
            for r in runs
        ]
        axes[0, 1].bar(
            positions + (index - 0.5) * 0.33, rx, width=0.31, color=color, label=label
        )
    axes[0, 1].set(title="Volume IP recebido", ylabel="MiB")
    for index, (direction, color) in enumerate((("dl", "#1d789d"), ("ul", "#b96234"))):
        delays = []
        for run in runs:
            flows = [
                f
                for f in run.flows
                if f["kind"] == "fl" and f["direction"] == direction
            ]
            rx = sum(number(f, "rx_packets") for f in flows)
            delays.append(
                sum(number(f, "delay_sum_ns") for f in flows) / rx / 1e6
                if rx
                else np.nan
            )
        axes[0, 2].bar(
            positions + (index - 0.5) * 0.33,
            delays,
            width=0.31,
            color=color,
            label=direction.upper(),
        )
    axes[0, 2].set(title="Atraso IP médio de FL", ylabel="ms por pacote recebido")
    for axis in axes.flat:
        axis.set_xticks(positions, labels, fontsize=9)
        axis.legend(loc="upper left", fontsize=9)
    return fig


def draw_signal(runs, datasets):
    fig, axes = new_figure(
        "Rádio · distribuições das medições da célula servidora",
        len(datasets),
        3,
        (14.0, 3.3 * len(datasets) + 0.6),
    )
    for i, dataset in enumerate(datasets):
        for j, (key, name, unit) in enumerate(
            (
                ("rsrp_dbm", "RSRP", "dBm"),
                ("sinr_db", "SINR LTE", "dB"),
                ("rsrq_db", "RSRQ NR", "dB"),
            )
        ):
            axis = axes[i, j]
            for run in (r for r in runs if r.dataset == dataset):
                ecdf(axis, [number(m, key) for m in run.radio], run)
            axis.set_title(f"{DATASETS[dataset]} · {name}")
            decorate_ecdf(axis, f"{name} ({unit})")
    return fig


def draw_handover_map(runs, datasets, streets, manifest):
    fig, axes = new_figure(
        "Mobilidade celular · onde ocorreram os eventos de rádio",
        len(datasets),
        2,
        (12.1, 5.0 * len(datasets)),
    )
    tracks = {t["id"]: np.asarray(t["waypoints"]) for t in manifest["vehicles"]}
    events = (
        ("handover_complete", "x", "#156444", "Handover concluído"),
        ("handover_failed", "+", "#cb7b22", "Handover com falha"),
        ("radio_link_failure", "o", "#bd3b49", "Falha de enlace"),
    )
    for i, dataset in enumerate(datasets):
        for j, rat in enumerate(("lte", "nr")):
            axis = axes[i, j]
            run = next((r for r in runs if r.dataset == dataset and r.rat == rat), None)
            if run is None:
                axis.set_visible(False)
                continue
            map_axis(axis, streets, manifest)
            for name, marker, color, label in events:
                coords = []
                for event in (
                    e
                    for e in run.events
                    if e["event"] == name and e["vehicle"] in tracks
                ):
                    track = tracks[event["vehicle"]]
                    coords.append(
                        [
                            np.interp(event["time_ns"], track[:, 0], track[:, k])
                            for k in (1, 2)
                        ]
                    )
                if coords:
                    x, y = np.asarray(coords).T
                    axis.scatter(
                        x,
                        y,
                        s=28,
                        marker=marker,
                        color=color,
                        alpha=0.62,
                        linewidth=1.0,
                        zorder=5,
                    )
            axis.set_title(run.label)
    handles = [
        Line2D([], [], linestyle="none", marker=marker, color=color, label=label)
        for _, marker, color, label in events
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=9)
    return fig


def draw_rsrp_map(runs, datasets, streets, manifest):
    fig, axes = new_figure(
        "Potência de referência nas posições observadas",
        len(datasets),
        2,
        (12.3, 4.90 * len(datasets)),
    )
    tracks = {track["id"]: track for track in manifest["vehicles"]}
    median_by_run = {}
    for run in runs:
        measurements = {}
        for event in run.events:
            if "rsrp_dbm" in event and event["rsrp_dbm"] is not None:
                measurements.setdefault(event["vehicle"], []).append(
                    (event["time_ns"], event["rsrp_dbm"])
                )
        bins = {}
        for vehicle, values in measurements.items():
            track = tracks[vehicle]
            times, power = np.asarray(values).T
            waypoints = np.asarray(track["waypoints"])
            present = (track["start_ns"] <= times) & (times < track["end_ns"])
            x = np.interp(times[present], waypoints[:, 0], waypoints[:, 1])
            y = np.interp(times[present], waypoints[:, 0], waypoints[:, 2])
            for ix, iy, dbm in zip(x // 25, y // 25, power[present], strict=True):
                bins.setdefault((ix, iy), []).append(dbm)
        median_by_run[run.label] = np.array(
            [
                ((x + 0.5) * 25, (y + 0.5) * 25, np.median(values))
                for (x, y), values in bins.items()
            ]
        ).reshape(-1, 3)
    dbm = np.concatenate([points[:, 2] for points in median_by_run.values()])
    if len(dbm):
        lo, hi = np.percentile(dbm, [2, 98])
        normalization = Normalize(lo, max(hi, lo + 1))
        color_scale = plt.cm.ScalarMappable(cmap="viridis", norm=normalization)
    for i, dataset in enumerate(datasets):
        for j, rat in enumerate(("lte", "nr")):
            axis = axes[i, j]
            run = next((r for r in runs if r.dataset == dataset and r.rat == rat), None)
            if run is None:
                axis.set_visible(False)
                continue
            map_axis(axis, streets, manifest)
            x, y, power = median_by_run[run.label].T
            if len(power):
                axis.scatter(
                    x,
                    y,
                    c=power,
                    cmap="viridis",
                    norm=normalization,
                    marker="s",
                    s=55,
                    linewidths=0,
                    zorder=4,
                )
            axis.set_title(run.label)
    if len(dbm):
        fig.colorbar(
            color_scale,
            ax=list(axes.flat),
            shrink=0.75,
            extend="both",
            label="RSRP mediano por quadrícula observada de 25 m (dBm)",
        )
    return fig


def draw_handover_time(runs, datasets, minutes):
    fig, axes = new_figure(
        "Mobilidade celular · handovers e falhas ao longo do tempo",
        2,
        len(datasets),
        (12.4, 7.1),
    )
    for i, dataset in enumerate(datasets):
        for run in (r for r in runs if r.dataset == dataset):
            for j, name in enumerate(("handover_complete", "radio_link_failure")):
                ticks = [
                    e["time_ns"] / NS / 60 for e in run.events if e["event"] == name
                ]
                axes[j, i].step(
                    [0, *ticks, minutes],
                    [*range(len(ticks) + 1), len(ticks)],
                    where="post",
                    color=run.color,
                    linewidth=1.7,
                    label=run.rat.upper(),
                )
        for j, title in enumerate(
            ("Handovers concluídos", "Falhas de enlace de rádio")
        ):
            axes[j, i].set(
                title=f"{DATASETS[dataset]} · {title.lower()}",
                ylabel="Eventos acumulados",
            )
            time_axis(axes[j, i], minutes)
            axes[j, i].legend(fontsize=9)
    return fig


def draw_partitions(runs, datasets, cache):
    fig, axes = new_figure(
        "Dados locais · distribuição de rótulos por veículo",
        len(datasets),
        2,
        (13.3, 4.5 * len(datasets)),
    )
    for i, dataset in enumerate(datasets):
        run = next(r for r in runs if r.dataset == dataset)
        dataset_type = {"cifar10": CIFAR10, "cifar100": CIFAR100}[dataset]
        training = dataset_type(cache / "cifar", train=True)
        labels = np.asarray(training.targets, dtype=np.int64)
        with np.load(run.path / "partitions.npz", allow_pickle=False) as index:
            ids = sorted(index.files, key=int)
            counts = np.asarray(
                [
                    np.bincount(labels[index[key]], minlength=len(training.classes))
                    for key in ids
                ]
            )
        axis = axes[i, 0]
        image = axis.imshow(
            np.ma.masked_equal(counts, 0),
            cmap="cividis",
            norm=LogNorm(vmin=1),
            aspect="auto",
        )
        gap = max(1, len(ids) // 12)
        axis.set(
            title=f"{DATASETS[dataset]} · composição não IID",
            xlabel="Classe",
            ylabel="Veículo",
        )
        axis.set_yticks(np.arange(0, len(ids), gap), ids[::gap])
        axis.grid(False)
        fig.colorbar(image, ax=axis, label="Exemplos de treino")
        axis = axes[i, 1]
        axis.barh(np.arange(len(ids)), counts.sum(axis=1), color="#316e82")
        axis.set(
            title=f"{DATASETS[dataset]} · tamanho das partições",
            xlabel="Exemplos por veículo",
            ylabel="Veículo",
        )
        axis.set_yticks(np.arange(0, len(ids), gap), ids[::gap])
        axis.invert_yaxis()
    return fig


def write_gallery(output, runs, manifest, geometry, figures):
    summaries = []
    for run in runs:
        summary = run.summary
        target = quote(os.path.relpath(run.path / "summary.json", start=output))
        summaries.append(
            f'<tr><th><a href="{target}">{run.label}</a></th>'
            f"<td>{summary['aggregated']}/{summary['rounds']}</td>"
            f"<td>{summary['accepted']}/{summary['selected']}</td>"
            f"<td>{summary['initial_test_accuracy']:.2%} → {summary['final_test_accuracy']:.2%}</td>"
            f"<td>{summary['handover_completed']}</td><td>{summary['radio_link_failures']}</td></tr>"
        )
    cards = []
    for name, title in figures:
        cards.append(
            f"<section><h2>{escape(title)}</h2>"
            f'<a href="{name}.png"><img loading="lazy" src="{name}.png" alt="{escape(title)}"></a>'
            f'<p><a href="{name}.png">PNG</a> · <a href="{name}.svg">SVG vetorial</a></p></section>'
        )
    minutes = manifest["simulation"]["duration"] / 60
    profile = " · ".join(
        sorted(
            {
                r.manifest["radio_profile"].get("channel", "3GPP completo")
                for r in runs
                if r.rat == "nr"
            }
        )
    )
    page = f"""<!doctype html>
<html lang="pt-BR">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FedAvg veicular em Bologna–Pasubio</title>
<style>
body{{color:#182937;background:#f2f6f8;font:16px/1.55 system-ui,sans-serif;margin:0}}
main{{max-width:1240px;margin:auto;padding:30px}}
header,section{{background:white;border:1px solid #d8e1e7;padding:20px 24px;margin:0 0 16px}}
h1,h2{{line-height:1.22}} h1{{font-size:2rem;margin:0 0 12px}} h2{{font-size:1.2rem;margin:0 0 12px}}
img{{width:100%;height:auto}} a{{color:#0d5d86;text-underline-offset:3px}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
th,td{{padding:8px 10px;border-bottom:1px solid #dce3e9;text-align:left}}
thead{{background:#e8f1f6}} p{{margin:8px 0}} .table{{overflow-x:auto}}
@media(max-width:650px){{main{{padding:10px}} header,section{{padding:14px}}}}
</style><main>
<header><h1>FedAvg veicular em Bologna–Pasubio</h1>
<p>{minutes:g} min simulados por execução · semente {manifest["seed"]} · {geometry["unique"]:,} IDs no recorte temporal do tráfego SUMO</p>
<p>{len(manifest["sites"])} células · {sum(t["client"] for t in manifest["vehicles"])} clientes FL · {sum(not t["client"] for t in manifest["vehicles"])} veículos de fundo</p>
<p>Os perfis usam as mesmas trajetórias equipadas e condições de treino dentro de cada dataset. O NR usa EPC e canal {escape(profile)}. A latência de treino usa a calibração de CPU registrada no manifesto.</p>
<div class="table"><table><thead><tr><th>Perfil</th><th>Rodadas agregadas</th><th>Updates aceitos</th><th>Acurácia inicial → final</th><th>Handovers</th><th>Falhas de enlace</th></tr></thead>
<tbody>{"".join(summaries)}</tbody></table></div>
<p>Os resultados são descritivos para este cenário e esta semente. Os gráficos de latência e vazão indicam o número de transferências concluídas por curva.</p></header>
{"".join(cards)}
</main></html>
"""
    (output / "index.html").write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=MODULE / ".cache")
    parser.add_argument("--net", type=Path)
    args = parser.parse_args()
    runs = [Run.load(path.resolve()) for path in args.runs]
    runs.sort(key=lambda run: (list(DATASETS).index(run.dataset), run.rat))
    if len(runs) != len({(run.dataset, run.rat) for run in runs}):
        parser.error("pass at most one run for each dataset and radio")
    datasets = list(dict.fromkeys(run.dataset for run in runs))
    manifest = runs[0].manifest
    minutes = manifest["simulation"]["duration"] / 60
    for dataset in datasets:
        if len({r.summary["pair_sha256"] for r in runs if r.dataset == dataset}) != 1:
            parser.error(f"{dataset} runs have different pair digests")
    track_fields = ("id", "source", "client", "start_ns", "end_ns", "waypoints")
    tracks = [
        {key: track[key] for key in track_fields} for track in manifest["vehicles"]
    ]
    for run in runs:
        if (
            run.summary["simulated_s"] != minutes * 60
            or run.manifest["sites"] != manifest["sites"]
            or run.manifest["trace"]["sha256"] != manifest["trace"]["sha256"]
            or run.manifest["mobility"]["bounds"] != manifest["mobility"]["bounds"]
            or [
                {key: track[key] for key in track_fields}
                for track in run.manifest["vehicles"]
            ]
            != tracks
        ):
            parser.error("runs must share the duration, deployment and SUMO traces")
    fcd = Path(manifest["trace"]["source"])
    streets, extent = road_geometry(args.net or fcd.parent / "pasubio_buslanes.net.xml")
    mobility = sumo_metrics(fcd, manifest, extent)
    figures = [
        (
            "cenario",
            "Malha, células e trajetórias",
            lambda: draw_scenario(manifest, streets, extent, mobility, minutes),
        ),
        (
            "mobilidade",
            "Fluxo e mobilidade",
            lambda: draw_mobility(manifest, mobility, minutes),
        ),
        (
            "aprendizado",
            "Acurácia e perda",
            lambda: draw_learning(runs, datasets, minutes),
        ),
        ("rodadas", "Participação e entrega", lambda: draw_rounds(runs, datasets)),
        (
            "latencias",
            "Latências de rede e treino",
            lambda: draw_delays(runs, datasets),
        ),
        ("vazao", "Vazão útil", lambda: draw_goodput(runs, datasets)),
        (
            "trafego",
            "Volume de comunicação",
            lambda: draw_traffic(runs, datasets, minutes),
        ),
        (
            "transporte",
            "Retransmissões e atraso IP",
            lambda: draw_network_overview(runs),
        ),
        ("sinal", "Qualidade do rádio", lambda: draw_signal(runs, datasets)),
        (
            "mapa-rsrp",
            "RSRP nas trajetórias observadas",
            lambda: draw_rsrp_map(runs, datasets, streets, manifest),
        ),
        (
            "mapa-radio",
            "Mapa de handovers e falhas",
            lambda: draw_handover_map(runs, datasets, streets, manifest),
        ),
        (
            "eventos-radio",
            "Evolução dos eventos de rádio",
            lambda: draw_handover_time(runs, datasets, minutes),
        ),
        (
            "particoes",
            "Partições locais",
            lambda: draw_partitions(runs, datasets, args.cache),
        ),
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    for name, title, render in figures:
        fig = render()
        fig.savefig(args.output / f"{name}.png", dpi=155)
        fig.savefig(args.output / f"{name}.svg")
        plt.close(fig)
        print(title, flush=True)
    write_gallery(
        args.output.resolve(),
        runs,
        manifest,
        mobility,
        [(name, title) for name, title, _ in figures],
    )


if __name__ == "__main__":
    main()
