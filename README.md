<!-- SPDX-FileCopyrightText: 2026 Lucas Pacheco -->
<!-- SPDX-License-Identifier: LicenseRef-MITNC-1.0 -->

# Vehicular federated learning in ns-3

A radio scheduler can influence which data a federated model learns from. A vehicle’s chance of contributing depends on where it drives, how long it takes to train and how much airtime it gets. When data are unevenly distributed across vehicles, connectivity can introduce sampling bias.

This project connects **PyTorch** to **ns-3.49** so you can study that relationship at the packet level over **LTE and 5G NR**. The weights a vehicle trains on are the bytes its simulated TCP connection delivered. The trained weights travel back through the same network.

You can trace **each aggregated model** back to the vehicles that contributed, the samples they held and the transfers that made the deadline.

[Build and run](#build-and-run) · [Read the results](#read-the-results) · [Extend the system](#extend-the-system)

## How a round works

```mermaid
flowchart LR
    T["Local SGD"] <-.-> V["Vehicles"]
    V <-->|"TCP over LTE or 5G NR"| S["Edge server"]
    S <-.-> A["Selection and FedAvg"]
```

The solid link carries model traffic through the simulated network. Both LTE and NR connect the vehicles to the edge server through an Evolved Packet Core (EPC) and a configurable backhaul. The dotted links are calls to a local Python process over a private Unix socket. Each vehicle has its own data partition and starts each training job from a fresh copy of the delivered model.

The [edge server](contrib/vehicular-fl/model/fl-application.cc) selects among vehicles that checked in before registration closed. A selected vehicle can start local training only after receiving the full FP32 model. Its upload must reach the server **in full and strictly before the deadline**. The server checks the round, model version, tensor layout and sample count, and accepts at most one update per vehicle.

If enough updates arrive to meet quorum, [FedAvg](contrib/vehicular-fl/python/vehicular_fl/learning.py) averages them in proportion to each vehicle’s local sample count. Otherwise the next round starts from the same global checkpoint. That distinction shows up in the results as two separate counts, **updates accepted** and **updates aggregated**.

### Two clocks govern training

**Simulated time** determines when an upload can begin. The simulator multiplies the number of local batches by a calibrated batch duration and a per-vehicle compute factor. The first run benchmarks CPU training and caches the result. Use `--ms-per-batch` to supply a measurement from your target hardware.

**Wall time** is what you spend waiting. By default, training runs synchronously. With `--workers N`, Python can start training after a complete download while ns-3 processes other events. The simulator collects the result at the scheduled completion time, so changing the worker count leaves the simulated compute budget intact.

## Build and run

The repository includes the ns-3 source tree. Start with Linux or macOS, Git, [uv](https://docs.astral.sh/uv/), CMake 3.25 or newer, and a C++23 toolchain. For 5G NR, install the Eigen3 and SQLite development packages as well.

```bash
git clone https://github.com/lsiddd/ns3-vehicular-fl.git
cd ns3-vehicular-fl
uv sync --locked --project contrib/vehicular-fl --python 3.12
source contrib/vehicular-fl/.venv/bin/activate
vehicular-fl prepare
vehicular-fl run
```

The locked Python environment includes PyTorch, TorchVision and SUMO. `prepare` downloads CIFAR-10 and builds the LTE simulator with examples and tests enabled. `run` uses the existing build and prints the path to a new results directory. After editing C++ sources, rebuild with `./ns3 build vehicular-fl-sim` from the repository root.

For **LTE and NR in the same build**, use `vehicular-fl prepare --rat nr` before running either radio. It fetches [5G-LENA v5.2](https://gitlab.com/cttc-lena/nr/-/tags/v5.2), verifies the pinned commit and applies the [QoS reattachment patch](contrib/vehicular-fl/patches/5g-lena-qfi-reattach.patch). Select the radio with `--rat lte` or `--rat nr` when running.

### Configuring an experiment

The [TOML presets](contrib/vehicular-fl/configs) hold the round schedule, client population, cell sites, radio settings, traffic and training parameters. Apply partial overrides with `--config`. Explicit command-line values take precedence. Run `vehicular-fl run --help` for the full interface.

| Component | Available choices |
| --- | --- |
| Mobility | SUMO trajectories from [Bologna–Pasubio](https://github.com/DLR-TS/sumo-scenarios/tree/79d2e1837a9683617393c69aaf754c6bc812e3f8/bologna/pasubio) or an external floating car data (FCD) trace, with vehicle entry and departure times |
| Learning | A convolutional network with IID or Dirichlet partitions of [CIFAR-10 or CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html). Fetch the second dataset with `vehicular-fl prepare --dataset cifar100 --assets-only`. |
| Network | LTE FDD or NR TDD, propagation and fading, handovers, background traffic, backhaul capacity, latency and queue size |
| Evaluation | `--eval-every` sets the interval in **model versions**. The default evaluates every version. Zero evaluates only the initial and final models. Every new version is checkpointed. |

## Read the results

Start with `summary.json`. It counts completed downloads, uploads started, updates accepted and contributions used in aggregation. The `missed_by_stage` breakdown identifies where selected vehicles stopped making progress.

| To inspect | Open |
| --- | --- |
| Round membership, quorum, model versions and test metrics | `rounds.csv` |
| Per-vehicle transfer times, partial streams and TCP retransmissions | `clients.csv` |
| Signal measurements, handovers and radio link failures | `radio.csv` |
| IP traffic, including headers and retransmissions | `flows.csv` |
| Event order and simulated timestamps in nanoseconds | `events.jsonl` |
| Training, evaluation, aggregation and simulator wall times | `performance.json` |

Use the round number and vehicle ID to connect a transfer in `clients.csv` to its events in `events.jsonl`. The vehicle ID also gives you the partition key in `partitions.npz`, which stores the indices of the training samples. Follow the model version in `rounds.csv` to the corresponding `model-*.bin` checkpoint. The tensor layout and resolved configuration live in `manifest.json`.

### Comparing LTE and NR

`vehicular-fl compare <lte-directory> <nr-directory>` checks that the runs share the same inputs, including trajectories, training partitions, initial weights, compute budgets, traffic and source fingerprints. Prepare NR before collecting the pair and keep the same calibration for both runs.

Interpret the comparison as a difference between **two deployments**. Carrier frequency, bandwidth, duplexing and the allocation of uplink and downlink resources all affect the outcome.

## Extend the system

The boundary between C++ and Python is the [`FlBackend` interface](contrib/vehicular-fl/model/fl-application.h). It lets you change the learning policy independently of the simulated transport.

- **Learning algorithms** live in [`learning.py`](contrib/vehicular-fl/python/vehicular_fl/learning.py). Implement `Strategy` for selection and aggregation or `LocalTrainer` for client optimization. Register the pair in `ALGORITHMS`.
- **Protocol timing** belongs to [`FlServer` and `FlVehicle`](contrib/vehicular-fl/model/fl-application.cc). They own registration, deadlines, quorum and the lifetime of each TCP session.
- **Radio and mobility** meet in [`fl-radio.cc`](contrib/vehicular-fl/examples/fl-radio.cc) and [`mobility.py`](contrib/vehicular-fl/python/vehicular_fl/mobility.py). These files configure cellular access and convert SUMO positions into vehicle tracks.

Two changes to the radio stack matter for measurement. The [LTE PHY](src/lte/model/lte-ue-phy.cc) monitors link failure independently of how often it records signal samples. The 5G-LENA patch replaces the existing QoS rule when a session reuses a flow identifier during reattachment.

### Verify a change

With the environment active and the simulator built, run the Python tests, including the live simulator connection, and the ns-3 test suite.

```bash
VFL_NS3_ROOT="$PWD" python -m unittest discover -s contrib/vehicular-fl/python/tests -v
./ns3 build test-runner
./test.py --no-build -s vehicular-fl
```

For changes to round timing or delivery, include a regression test that checks which updates reached the server and which model version it produced.

---

Built on [ns-3](https://www.nsnam.org/), [5G-LENA](https://5g-lena.cttc.es/) and [Eclipse SUMO](https://eclipse.dev/sumo/). The aggregation rule follows [McMahan et al. (2017)](https://proceedings.mlr.press/v54/mcmahan17a.html).

## Licensing

The ns-3 simulator, the C++ FL applications and the integrated Python training backend remain under [GPL-2.0-only](LICENSES/GPL-2.0-only.txt). Individual upstream files retain their own notices. See [AUTHORS](AUTHORS) and [LICENSE](LICENSE).

This README, the [TOML presets](contrib/vehicular-fl/configs) and the [standalone plotting tool](contrib/vehicular-fl/tools/plot_campaign.py) are separately licensed under [MIT + NO CLAUDE (MITNC-1.0)](LICENSES/LicenseRef-MITNC-1.0.txt). The files carry the identifier `LicenseRef-MITNC-1.0`. Section 2 excludes Anthropic and the other parties it defines. That restriction also follows derivatives of the covered material. It places no additional conditions on GPL-covered software or third-party datasets.
