# SPDX-License-Identifier: GPL-2.0-only
"""CIFAR partitions, model serialization and federated learning policies."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import statistics
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import CIFAR10, CIFAR100

from .timing import Timings

DATASETS = {"cifar10": CIFAR10, "cifar100": CIFAR100}
NORMALIZATION = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
}


def partition(
    labels: np.ndarray,
    vehicles: list[int],
    seed: int,
    method: str,
    alpha: float,
    limit: int = 0,
    minimum: int = 8,
) -> dict[int, np.ndarray]:
    """Allocate each chosen training example exactly once."""
    if not vehicles or len(set(vehicles)) != len(vehicles):
        raise ValueError("partitioning requires distinct vehicle IDs")
    if method not in {"iid", "dirichlet"} or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("choose iid or dirichlet with a positive alpha")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    indices = rng.permutation(len(labels))
    if limit:
        indices = indices[:limit]
    if len(indices) < minimum * len(vehicles):
        raise ValueError("too few training examples for the requested vehicle count")
    vehicles = sorted(vehicles)
    if method == "iid":
        return dict(zip(vehicles, np.array_split(indices, len(vehicles)), strict=True))

    labels_by_index = labels[indices]
    grouped = [
        indices[labels_by_index == label] for label in np.unique(labels_by_index)
    ]
    for _ in range(100):
        shards: list[list[np.ndarray]] = [[] for _ in vehicles]
        for group in grouped:
            counts = rng.multinomial(len(group), rng.dirichlet([alpha] * len(vehicles)))
            for pieces, piece in zip(
                shards, np.split(group, counts.cumsum()[:-1]), strict=True
            ):
                pieces.append(piece)
        parts = [np.concatenate(pieces) for pieces in shards]
        if min(map(len, parts)) >= minimum:
            return dict(zip(vehicles, parts, strict=True))
    raise ValueError(
        "cannot satisfy the partition minimum with this Dirichlet configuration"
    )


class CifarCnn(nn.Module):
    """Three convolutional blocks with state that is entirely floating point."""

    def __init__(self, classes: int):
        super().__init__()
        layers = []
        inputs = 3
        for width in (32, 64, 128):
            layers.extend(
                (
                    nn.Conv2d(inputs, width, 3, padding=1, bias=False),
                    nn.GroupNorm(8, width),
                    nn.ReLU(),
                    nn.Conv2d(width, width, 3, padding=1, bias=False),
                    nn.GroupNorm(8, width),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                )
            )
            inputs = width
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(inputs, classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images).mean(dim=(2, 3)))


class TensorLayout:
    """Canonical little-endian FP32 payload, ordered by state_dict key."""

    def __init__(self, model: nn.Module):
        state = model.state_dict()
        if any(tensor.dtype != torch.float32 for tensor in state.values()):
            raise ValueError("this tensor layout requires a fully FP32 model")
        self.fields = [
            {"name": name, "shape": list(state[name].shape), "dtype": "float32-le"}
            for name in sorted(state)
        ]
        self.size = 4 * sum(math.prod(field["shape"]) for field in self.fields)
        self.digest = hashlib.sha256(
            json.dumps(self.fields, sort_keys=True).encode()
        ).hexdigest()

    def encode(self, model: nn.Module) -> bytes:
        state = model.state_dict()
        return b"".join(
            np.asarray(state[field["name"]].cpu(), dtype="<f4").tobytes()
            for field in self.fields
        )

    def decode(self, payload: bytes) -> np.ndarray:
        if len(payload) != self.size:
            raise ValueError("model payload size differs from its tensor layout")
        values = np.frombuffer(payload, dtype="<f4")
        if not np.isfinite(values).all():
            raise ValueError("model contains a non-finite parameter")
        return values

    def load(self, model: nn.Module, payload: bytes) -> None:
        values = self.decode(payload)
        state = {}
        offset = 0
        for field in self.fields:
            length = math.prod(field["shape"])
            tensor = (
                values[offset : offset + length]
                .astype(np.float32)
                .reshape(field["shape"])
            )
            state[field["name"]] = torch.from_numpy(tensor)
            offset += length
        model.load_state_dict(state, strict=True)


class CifarData:
    """Training partitions and the independent official test split."""

    def __init__(self, name: str, root: Path, download: bool = False):
        dataset = DATASETS[name]
        self.train = dataset(root, train=True, download=download)
        self.test = dataset(root, train=False)
        self.classes = len(self.train.classes)
        self.train_labels = np.asarray(self.train.targets, dtype=np.int64)
        self.test_labels = np.asarray(self.test.targets, dtype=np.int64)
        mean, std = NORMALIZATION[name]
        self.mean = torch.tensor(mean).reshape(1, 3, 1, 1)
        self.std = torch.tensor(std).reshape(1, 3, 1, 1)

    def batch(
        self, indices: np.ndarray, rng: np.random.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dataset, labels = (
            (self.test, self.test_labels)
            if rng is None
            else (
                self.train,
                self.train_labels,
            )
        )
        images = torch.from_numpy(dataset.data[indices]).permute(0, 3, 1, 2)
        if rng is not None:
            padded = F.pad(images, (4, 4, 4, 4))
            offsets = rng.integers(0, 9, size=(len(images), 2))
            flips = rng.integers(0, 2, size=len(images))
            crops = [
                image[:, y : y + 32, x : x + 32]
                for image, (x, y) in zip(padded, offsets, strict=True)
            ]
            images = torch.stack(
                [
                    image.flip((2,)) if flip else image
                    for image, flip in zip(crops, flips, strict=True)
                ]
            )
        images = images.float().div_(255.0).sub_(self.mean).div_(self.std)
        return images.contiguous(), torch.from_numpy(labels[indices])


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int
    batch_size: int
    learning_rate: float


@dataclass(frozen=True)
class ReceivedUpdate:
    vehicle: int
    samples: int
    values: np.ndarray


class Strategy(Protocol):
    """Server-side FL decisions, independent of the network."""

    def select(self, round_id: int, ready: list[int], target: int) -> list[int]: ...

    def aggregate(self, base: bytes, updates: list[ReceivedUpdate]) -> bytes: ...


class LocalTrainer(Protocol):
    """Vehicle-side optimization on a delivered model and a local shard."""

    def train(
        self, base: bytes, indices: np.ndarray, round_id: int, vehicle: int
    ) -> bytes: ...


class FedAvg:
    """Uniform selection from successful check-ins and sample-weighted model averaging."""

    def __init__(self, seed: int):
        self.seed = seed

    def select(self, round_id: int, ready: list[int], target: int) -> list[int]:
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 2, round_id]))
        return sorted(
            map(int, rng.choice(sorted(ready), min(len(ready), target), replace=False))
        )

    def aggregate(self, base: bytes, updates: list[ReceivedUpdate]) -> bytes:
        if not updates or any(update.samples <= 0 for update in updates):
            raise ValueError("FedAvg requires positive sample counts")
        values = np.zeros(len(base) // 4, dtype=np.float64)
        samples = sum(update.samples for update in updates)
        for update in sorted(updates, key=lambda u: u.vehicle):
            values += update.values.astype(np.float64) * (update.samples / samples)
        return values.astype("<f4").tobytes()


class SgdTrainer:
    """Train a fresh local model from the received round parameters."""

    def __init__(
        self, data: CifarData, layout: TensorLayout, config: TrainingConfig, seed: int
    ):
        self.data = data
        self.layout = layout
        self.config = config
        self.seed = seed

    @staticmethod
    def step(
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        batch: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        images, labels = batch
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(model(images), labels).backward()
        optimizer.step()

    def train(
        self, base: bytes, indices: np.ndarray, round_id: int, vehicle: int
    ) -> bytes:
        rng = np.random.default_rng(
            np.random.SeedSequence([self.seed, 3, round_id, vehicle])
        )
        model = CifarCnn(self.data.classes)
        self.layout.load(model, base)
        optimizer = torch.optim.SGD(model.parameters(), lr=self.config.learning_rate)
        for _ in range(self.config.epochs):
            order = rng.permutation(indices)
            for offset in range(0, len(order), self.config.batch_size):
                batch_indices = order[offset : offset + self.config.batch_size]
                self.step(model, optimizer, self.data.batch(batch_indices, rng))
        return self.layout.encode(model)


ALGORITHMS = {"fedavg": (FedAvg, SgdTrainer)}


def evaluate(data: CifarData, layout: TensorLayout, payload: bytes) -> dict:
    """Report example-weighted cross entropy and accuracy on the official test set."""
    model = CifarCnn(data.classes).eval()
    layout.load(model, payload)
    loss, correct = 0.0, 0
    with torch.inference_mode():
        for offset in range(0, len(data.test), 128):
            images, labels = data.batch(
                np.arange(offset, min(offset + 128, len(data.test)))
            )
            prediction = model(images)
            loss += F.cross_entropy(prediction, labels, reduction="sum").item()
            correct += prediction.argmax(dim=1).eq(labels).sum().item()
    return {
        "test_loss": loss / len(data.test),
        "test_accuracy": correct / len(data.test),
        "test_examples": len(data.test),
    }


def calibrate(data: CifarData, config: TrainingConfig) -> dict:
    """Benchmark the CPU training step, including the same CIFAR batch transforms."""
    rng = np.random.default_rng(0)
    model = CifarCnn(data.classes)
    optimizer = torch.optim.SGD(model.parameters(), lr=config.learning_rate)
    elapsed = []
    for trial in range(16):
        indices = rng.choice(len(data.train), config.batch_size, replace=False)
        start = time.perf_counter_ns()
        SgdTrainer.step(model, optimizer, data.batch(indices, rng))
        if trial >= 4:
            elapsed.append(time.perf_counter_ns() - start)
    return {
        "batch_ns": round(statistics.median(elapsed)),
        "batch_size": config.batch_size,
        "torch": torch.__version__,
        "host": platform.platform(),
        "threads": torch.get_num_threads(),
        "method": "median of 12 CPU SGD batches after 4 warm-up batches",
    }


class LearningSession:
    """Training state driven by network-delivery events from ns-3."""

    def __init__(
        self,
        data: CifarData,
        training: TrainingConfig,
        partitions: dict[int, np.ndarray],
        algorithm: str,
        seed: int,
        output: Path,
        *,
        rounds: int | None = None,
        eval_every: int = 1,
        workers: int = 0,
    ):
        if eval_every < 0 or (eval_every != 1 and not rounds):
            raise ValueError(
                "sparse evaluation requires a round count and a nonnegative interval"
            )
        self.rounds = rounds
        self.eval_every = eval_every
        torch.manual_seed(seed)
        model = CifarCnn(data.classes)
        self.layout = TensorLayout(model)
        self.global_model = self.layout.encode(model)
        strategy, trainer = ALGORITHMS[algorithm]
        self.strategy: Strategy = strategy(seed)
        self.trainer: LocalTrainer = trainer(data, self.layout, training, seed)
        self.data = data
        self.partitions = partitions
        self.output = output
        self.version = 0
        self.round_id = 0
        self.selected: set[int] | None = None
        self.updates: dict[int, ReceivedUpdate] = {}
        self.pending: dict[int, Future[bytes]] = {}
        self.started: set[int] = set()
        self.timings = Timings()
        with self.timings.measure("initial_evaluation"):
            self.metrics = evaluate(data, self.layout, self.global_model)
        self.checkpoint()
        self.pool = ThreadPoolExecutor(max_workers=workers) if workers else None

    def close(self) -> None:
        """Release workers on both normal exit and simulator failure."""
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)

    def checkpoint(self) -> None:
        path = self.output / f"model-{self.version:04d}.bin"
        temporary = path.with_suffix(".tmp")
        with self.timings.measure("checkpoint"):
            temporary.write_bytes(self.global_model)
            temporary.replace(path)

    def _assign(
        self, round_id: int, ready: list[int], target: int
    ) -> tuple[dict, bytes]:
        if (
            round_id != self.round_id + 1
            or self.selected is not None
            or (self.rounds is not None and round_id > self.rounds)
        ):
            raise ValueError("unexpected round at ASSIGN")
        registered = set(ready)
        if len(registered) != len(ready) or not registered.issubset(self.partitions):
            raise ValueError("invalid check-in list")
        selected = self.strategy.select(round_id, ready, target)
        if (
            len(selected) > target
            or len(selected) != len(set(selected))
            or not set(selected).issubset(registered)
        ):
            raise ValueError("strategy returned an invalid cohort")
        self.round_id = round_id
        self.selected = set(selected)
        return {"vehicles": selected}, self.global_model if selected else b""

    def _finish(self, aggregate: bool) -> tuple[dict, bytes]:
        # Jobs for vehicles that left before upload cannot contribute to later rounds.
        for job in self.pending.values():
            job.cancel()
        self.pending.clear()
        self.started.clear()
        if aggregate:
            with self.timings.measure("aggregation"):
                model = self.strategy.aggregate(
                    self.global_model, list(self.updates.values())
                )
                self.layout.decode(model)
            self.global_model = model
            self.version += 1
            self.metrics = None
            self.checkpoint()
        # The last scheduled round can fail quorum with an unevaluated model.
        if self.metrics is None and (
            self.round_id == self.rounds
            or (self.eval_every and self.version % self.eval_every == 0)
        ):
            with self.timings.measure("evaluation"):
                self.metrics = evaluate(self.data, self.layout, self.global_model)
        self.updates.clear()
        self.selected = None
        return {
            **(
                self.metrics
                or {"test_accuracy": None, "test_loss": None, "test_examples": 0}
            ),
            "model_version": self.version,
            "model_sha256": hashlib.sha256(self.global_model).hexdigest(),
        }, b""

    def _train(self, model: bytes, round_id: int, vehicle: int) -> bytes:
        with self.timings.measure("training"):
            return self.trainer.train(
                model, self.partitions[vehicle], round_id, vehicle
            )

    def _accept(self, vehicle: int, samples: int, payload: bytes) -> bool:
        if (
            vehicle in self.pending
            or vehicle in self.updates
            or samples != len(self.partitions[vehicle])
        ):
            return False
        try:
            values = self.layout.decode(payload)
        except ValueError:
            return False
        self.updates[vehicle] = ReceivedUpdate(vehicle, samples, values)
        return True

    def handle(self, fields: dict, payload: bytes) -> tuple[dict, bytes]:
        operation = fields["type"]
        round_id = fields["round"]
        if operation == "ASSIGN":
            return self._assign(round_id, fields["ready"], fields["target"])
        if self.selected is None or round_id != self.round_id:
            raise ValueError("worker request references the wrong round")
        if operation == "FINISH":
            return self._finish(fields["aggregate"])

        vehicle = fields["vehicle"]
        if vehicle not in self.selected:
            raise ValueError("worker request references an unselected vehicle")
        if operation in {"TRAIN", "SUBMIT"}:
            if vehicle in self.started:
                raise ValueError("duplicate training request")
            if payload != self.global_model:
                raise ValueError(
                    "vehicle received a different global model than assigned"
                )
            if operation == "SUBMIT":
                if self.pool is None:
                    raise ValueError("background training is disabled")
                # All jobs share the immutable, byte-verified round model.
                self.pending[vehicle] = self.pool.submit(
                    self._train, self.global_model, round_id, vehicle
                )
            self.started.add(vehicle)
            if operation == "TRAIN":
                return {}, self._train(payload, round_id, vehicle)
            return {}, b""
        if operation == "COLLECT":
            if payload or vehicle not in self.pending:
                raise ValueError("invalid training result request")
            with self.timings.measure("training_wait"):
                return {}, self.pending.pop(vehicle).result()
        if operation == "ACCEPT":
            return {"accepted": self._accept(vehicle, fields["samples"], payload)}, b""
        raise ValueError(f"unknown worker operation {operation}")
