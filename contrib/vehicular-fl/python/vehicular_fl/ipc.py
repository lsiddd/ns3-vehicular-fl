# SPDX-License-Identifier: GPL-2.0-only
"""Driver for the private, synchronous ns-3 training connection."""

from __future__ import annotations

import json
import os
import signal
import socket
import struct
import subprocess
import tempfile
import time
from pathlib import Path

from .learning import LearningSession

MAX_METADATA = 16 * 1024
MAX_BODY = 64 * 1024 * 1024


def read_exact(
    channel: socket.socket, size: int, eof_allowed: bool = False
) -> bytes | None:
    buffer = bytearray(size)
    view = memoryview(buffer)
    while view:
        received = channel.recv_into(view)
        if received == 0:
            if eof_allowed and len(view) == size:
                return None
            raise EOFError("closed in the middle of an IPC frame")
        view = view[received:]
    return bytes(buffer)


def receive(channel: socket.socket) -> tuple[dict, bytes] | None:
    prefix = read_exact(channel, 4, eof_allowed=True)
    if prefix is None:
        return None
    (size,) = struct.unpack("!I", prefix)
    if not 0 < size <= MAX_METADATA:
        raise ValueError("invalid IPC metadata size")
    fields = json.loads(read_exact(channel, size))
    if not isinstance(fields, dict) or fields.get("protocol") != 1:
        raise ValueError("invalid IPC protocol version")
    payload_size = fields.get("payload_bytes")
    if type(payload_size) is not int or not 0 <= payload_size <= MAX_BODY:
        raise ValueError("invalid IPC payload size")
    return fields, read_exact(channel, payload_size)


def send(channel: socket.socket, fields: dict, payload: bytes = b"") -> None:
    encoded = json.dumps(
        {**fields, "protocol": 1, "payload_bytes": len(payload)}, allow_nan=False
    ).encode()
    if len(encoded) > MAX_METADATA or len(payload) > MAX_BODY:
        raise ValueError("IPC reply exceeds its size limit")
    channel.sendall(struct.pack("!I", len(encoded)) + encoded)
    channel.sendall(payload)


def _serve(channel: socket.socket, learning: LearningSession) -> None:
    while (request := receive(channel)) is not None:
        fields, payload = request
        request_id = fields["request_id"]
        try:
            reply, body = learning.handle(fields, payload)
            send(channel, {"request_id": request_id, "ok": True, **reply}, body)
            if fields["type"] == "FINISH":
                accuracy = reply["test_accuracy"]
                metric = (
                    "not evaluated"
                    if accuracy is None
                    else f"test accuracy {accuracy:.2%}"
                )
                print(
                    f"Round {fields['round']} | model {reply['model_version']} | {metric}",
                    flush=True,
                )
        except Exception as error:
            try:
                send(
                    channel,
                    {"request_id": request_id, "ok": False, "error": str(error)[:2000]},
                )
            except OSError:
                # Keep the original error if the simulator has already exited.
                pass
            raise


def _accept(listener: socket.socket, process: subprocess.Popen) -> socket.socket:
    listener.settimeout(0.25)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and process.poll() is None:
        try:
            return listener.accept()[0]
        except TimeoutError:
            continue
    raise RuntimeError("ns-3 did not connect to the training process")


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                break
            try:
                process.wait(timeout=3)
                break
            except subprocess.TimeoutExpired:
                continue


def simulate(repo: Path, output: Path, learning: LearningSession) -> float:
    """Launch a standard ns-3 target and serve training requests until it exits."""
    start = time.perf_counter()
    diagnostics = output / "ns3.log"
    with tempfile.TemporaryDirectory(prefix="vfl-", dir="/tmp") as directory:
        path = str(Path(directory) / "worker")
        with (
            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener,
            diagnostics.open("w", encoding="utf-8") as log,
        ):
            listener.bind(path)
            listener.listen(1)
            command = [
                str(repo / "ns3"),
                "run",
                "--no-build",
                "vehicular-fl-sim",
                "--",
                f"--config={output / 'manifest.json'}",
                f"--worker={path}",
                f"--output={output}",
            ]
            process = subprocess.Popen(
                command,
                cwd=repo,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                with _accept(listener, process) as channel:
                    _serve(channel, learning)
                if process.wait(timeout=30) != 0:
                    raise RuntimeError("ns-3 failed")
            except subprocess.TimeoutExpired as error:
                raise RuntimeError(
                    f"ns-3 did not exit after EOF. See {diagnostics}"
                ) from error
            except (RuntimeError, OSError, EOFError, ValueError) as error:
                log.flush()
                raise RuntimeError(f"{error} (simulator log: {diagnostics})") from error
            finally:
                _stop(process)
    return time.perf_counter() - start
