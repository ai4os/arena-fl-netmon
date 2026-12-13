# Configuration and outputs

A run has two kinds of settings:

- the **run config**: what the app does (rounds, learning rate, …). Defaults are in
  `pyproject.toml` under `[tool.flwr.app.config]`; override them with `--run-config`.
- the **federation config**: how the simulation is set up (number of simulated clients, CPU/GPU
  per client). Set with `--federation-config` on the command line.

```bash
flwr run . local --stream \
  --run-config "num-server-rounds=30 num-clients=6 learning-rate=0.005" \
  --federation-config "num-supernodes=6"
```

`--run-config` takes space-separated `key=value` pairs in TOML syntax: strings need quotes,
e.g. `dataset='household-power'` or `data-dir='/abs/path/data'`.

## Run config

| Key | Default | Meaning |
|---|---|---|
| `dataset` | `network-monitoring` | `network-monitoring` or `household-power` (see [method.md](method.md#1-data)) |
| `num-server-rounds` | 5 | number of FL rounds |
| `num-clients` | 3 | number of clients; the server waits for this many in every round. **Must equal `num-supernodes`.** Also the number of data partitions. Typical values: 3, 6, 10 |
| `fraction-train` | 1.0 | fraction of clients that train in each round (1.0 = all clients every round) |
| `fraction-evaluate` | 1.0 | fraction of clients that report validation loss each round (0 = none) |
| `local-epochs` | 1 | local training epochs per round |
| `batch-size` | 128 | minibatch size (training and evaluation) |
| `learning-rate` | 0.01 | Adam learning rate |
| `seed` | 0 | seed for the initial model, the data split and the clients' random streams |
| `device` | `auto` | `auto` (GPU if visible, else CPU), `cpu` or `cuda`. With `cuda`, the run stops if a client sees no GPU |
| `data-dir` | `""` | directory with the dataset files (downloaded there if missing); empty = see below |
| `out-dir` | `outputs` | where result folders are created. A relative path is resolved in the working directory of the Flower processes, i.e. where the local SuperLink was started (normally where you first ran `flwr run`). Use an absolute path to be sure |

**Where the data are.** The dataset files live in one data directory: the run config
`data-dir`, else the environment variable `FL_NETMON_DATA_DIR`, else `data/` in the working
directory of the Flower processes. Flower runs the app from a copy of the code (under
`~/.flwr/apps` or `$FLWR_HOME/apps`), and its processes run in the directory where the local
SuperLink was started. Running `flwr run` from the repository root therefore uses the
repository's `data/` without setting anything. If you start it elsewhere, pass
`data-dir='/abs/path/to/data'`. The Slurm script always passes an absolute `data-dir`.

A missing file is downloaded automatically when a run needs it. Since the server and every
client load the data, download in advance (`python -m fl_netmon.download`) so that they do not
all download at the same time; the Slurm script does this before starting the run.

## Federation config

Keys accepted by the local simulation in Flower 1.30:

| Key | Meaning |
|---|---|
| `num-supernodes` | number of simulated clients |
| `client-resources-num-cpus` | CPU cores reserved per client (Ray) |
| `client-resources-num-gpus` | GPU share per client, e.g. `0.3333` = three clients on one GPU. A client gets no GPU if this is 0 |
| `init-args-num-cpus`, `init-args-num-gpus` | total CPUs / GPUs Ray may use on the machine |

The Slurm script sets all of them from the job's resources (see [perun.md](perun.md)).

## Outputs

Each run creates

```
<out-dir>/<dataset>_fl_fedavg_iid_clients_<M>_rounds_<R>_seed_<s>_<YYYYMMDD-HHMMSS>/
  final_model.pt     state_dict of the final global model (PyTorch)
  history.json       configuration and all metrics
```

(`<dataset>` with `_` instead of `-`, e.g. `household_power_fl_fedavg_iid_clients_3_...`.)

`history.json`:

```json
{
  "config":       { "num-server-rounds": 30, "num-clients": 3, "...": "..." },
  "server_eval":  { "0": {"test_loss": 0.127, "test_mae": 0.339},
                    "1": {"test_loss": 0.024, "test_mae": 0.124, "round_time_s": 31.8} },
  "client_train": { "1": {"train_loss": 0.038} },
  "client_eval":  { "1": {"val_loss": 0.020, "val_mae": 0.114} }
}
```

Keys of the per-round dictionaries are round numbers. The metrics are described in
[method.md](method.md#5-metrics).

Load the final model:

```python
import torch
from fl_netmon.model import GRUForecaster

model = GRUForecaster(n_features=2)
model.load_state_dict(torch.load("outputs/<experiment>/final_model.pt"))
model.eval()
```
