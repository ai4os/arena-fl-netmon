# arena-fl-netmon: federated learning on time series

A small, complete **federated learning (FL)** example for the EOSC-ARENA project: several
clients jointly train a **GRU forecaster** on time series without sharing their data.
Two public datasets are supported: **network monitoring** (network traffic) and
**household power consumption**. Built with [Flower](https://flower.ai) 1.30 (simulation
engine) and PyTorch. It runs on a laptop (CPU) or on the **Perun** supercomputer (SAS,
Bratislava) on 1 GPU via Slurm.

The data pipelines and the model are taken from earlier work on these datasets by the authors:

> H. Kokin, O. Lytvyn, G. Nguyen. *Local versus central differential privacy under final-model
> privacy attacks in low-client-count cross-silo federated learning.* Scientific Reports, 2026.
> doi:[10.1038/s41598-026-70584-5](https://doi.org/10.1038/s41598-026-70584-5)

This repository contains **plain federated averaging (FedAvg)** only. It is meant as a clear
starting point ("hello world"); see [Scope](#scope).

## At a glance

| | |
|---|---|
| Task | predict the next value of 2 features from the previous 24 time steps |
| Datasets | `network-monitoring` (default) and `household-power`, downloaded from their public sources on first use ([Datasets](#datasets)) |
| Model | 4 stacked GRUs (16-80-40-96 units) + linear layer with sigmoid, 79,058 parameters |
| FL | FedAvg, 3 clients by default (IID split), full participation, 1 local epoch per round |
| Metric | MSE (loss) and MAE on a held-out test split, evaluated by the server every round |
| Typical result | test MSE after 30 rounds with 3 clients: ≈ 0.002 network monitoring, ≈ 0.006 household power (untrained model: 0.13–0.14) |

## Datasets

The data files are **not** stored in this repository. They are downloaded into `data/` the
first time a run needs them, or in advance with

```bash
python -m fl_netmon.download                       # both datasets (about 24 MB)
python -m fl_netmon.download household-power       # only one
```

The download is checked against a SHA-256 checksum.

| Name (`dataset=`) | Content | Source |
|---|---|---|
| `network-monitoring` | 5,307 steps (10-minute intervals, 2021-04-15 → 2021-05-26) of network-monitoring aggregates; features `http_count_uid_in`, `ssl_count_uid_in` (incoming HTTP / SSL connections) | file [`buffer_2021-04-15_2021-05-26.tsv`](https://github.com/privacy-security/aiops/blob/main/tools/kafka-services/mods_models/scrapbook_code/buffer_2021-04-15_2021-05-26.tsv) in [privacy-security/aiops](https://github.com/privacy-security/aiops) |
| `household-power` | 2,075,259 minute measurements (2006-12 → 2010-11) of one household, averaged to 34,589 hours; features `Global_active_power`, `Global_reactive_power` (kW) | [UCI Machine Learning Repository, dataset 235](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) (G. Hébrail, A. Bérard, 2012, doi:[10.24432/C58K54](https://doi.org/10.24432/C58K54), CC BY 4.0) |

Preprocessing of each dataset: [docs/method.md](docs/method.md#2-preprocessing-fl_netmondatasetpy).

## Quick start (local, CPU)

Requires Python 3.10–3.13 and internet access for the first download of the data.

```bash
git clone https://github.com/ai4os/arena-fl-netmon.git && cd arena-fl-netmon
python -m venv .venv
source .venv/bin/activate            # Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m fl_netmon.download         # datasets into data/
python -m pytest tests -q            # optional: quick checks of data, model and training (~30 s)
flwr run . local --stream --federation-config "num-supernodes=3"
```

The run trains on network monitoring for 5 rounds (about one minute; the first round includes
start-up time) and prints the test loss after each round. The final model and all metrics are
written to `outputs/<experiment>/` (`final_model.pt`, `history.json`).

Change settings with `--run-config`, for example the household-power dataset, or 30 rounds
with 6 clients:

```bash
flwr run . local --stream --run-config "dataset='household-power'" \
  --federation-config "num-supernodes=3"

flwr run . local --stream \
  --run-config "num-server-rounds=30 num-clients=6 seed=1" \
  --federation-config "num-supernodes=6"
```

Notes:

- Run `flwr` from the repository root, with the virtual environment **activated**: it starts a
  `flower-superlink` process from `PATH`. That local SuperLink keeps running in the background
  and is reused by later runs.
- `num-clients` (run config) must equal `num-supernodes` (federation config).
- On Windows, if `flwr` fails with `'charmap' codec can't encode character`, set
  `$env:PYTHONUTF8 = "1"` in the shell first.

## Run on Perun (1 GPU)

Short version (full guide, including the one-time setup, in [docs/perun.md](docs/perun.md)):

```bash
# once, on a GPU node (GPU nodes are aarch64; a venv built on the x86 login node does not work there)
srun -A <account> -p gpu_short -N1 -G1 -c 16 -t 01:00:00 --pty /bin/bash
module load Python/3.12.3-GCCcore-13.3.0
python -m venv ~/venvs/fl-netmon-gpu && source ~/venvs/fl-netmon-gpu/bin/activate
pip install --upgrade pip && pip install torch && pip install -e "$HOME/arena-fl-netmon[dev]"
exit

# every run, from the repository root on the login node
mkdir -p logs
sbatch -A <account> slurm/run_gpu.sbatch "num-server-rounds=30"
sbatch -A <account> slurm/run_gpu.sbatch "num-server-rounds=30 dataset='household-power'"
tail -f logs/fl-netmon_<jobid>.out
```

All simulated clients share the one GPU. The job downloads the datasets itself if they are missing.

## Documentation

| Document | Contents |
|---|---|
| [docs/method.md](docs/method.md) | datasets, preprocessing, model, the FL algorithm, metrics, reference results |
| [docs/configuration.md](docs/configuration.md) | every configuration key, the federation settings, and the output files |
| [docs/perun.md](docs/perun.md) | step-by-step guide for Perun: getting the code (also from a private repository), environment, Slurm script, monitoring, interactive runs, troubleshooting |

## Repository layout

```
pyproject.toml            package, dependencies, Flower app definition and default run config
fl_netmon/
  dataset.py              download, preprocessing, windowing, IID partitioning
  download.py             `python -m fl_netmon.download`: fetch the datasets
  model.py                GRU forecaster
  task.py                 local training / evaluation loops, seeding, device selection
  client_app.py           Flower ClientApp: local training and validation on one client's data
  server_app.py           Flower ServerApp: FedAvg, test evaluation each round, saves results
slurm/run_gpu.sbatch      Slurm job script for 1 GPU on Perun
data/                     downloaded datasets (not in git)
tests/                    quick checks (pytest)
docs/                     documentation
```

## Scope

This is a **simulation**: all clients run as processes on one machine and the data split is
artificial (one dataset divided into IID parts). There is no client isolation, TLS or
authentication. It demonstrates the FL pipeline; it is not a secure deployment.

Privacy-enhancing technologies (for example differential privacy or secure aggregation) and
attack evaluations are not part of this repository. The client code marks the place where
mechanisms acting on the client update would go (`fl_netmon/client_app.py`).

## Citation

If you use this code, please cite:

```bibtex
@article{kokin2026local,
  title   = {Local versus central differential privacy under final-model privacy attacks in
             low-client-count cross-silo federated learning},
  author  = {Kokin, Hlib and Lytvyn, Oleksandr and Nguyen, Giang},
  journal = {Scientific Reports},
  year    = {2026},
  doi     = {10.1038/s41598-026-70584-5}
}
```

## Acknowledgements

Developed within the EOSC-ARENA project (Horizon Europe). Computations were run on the Perun
supercomputer at the Slovak Academy of Sciences (SAS).

## License

Apache-2.0, see [LICENSE](LICENSE).
