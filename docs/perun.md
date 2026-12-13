# Running on Perun (SAS) with 1 GPU

Perun is the supercomputer of the Slovak Academy of Sciences (SAS) in Bratislava.
User documentation: <https://userdocs.hpc.sav.sk/>. (The "PERUN" at TUKE Košice is a different
machine; its documentation does not apply.)

This guide assumes you can log in with SSH and have a Slurm **project account** (shown below as
`<account>`; list yours with `sacctmgr -nP show assoc user=$USER format=account`).

## What is special about Perun

| | |
|---|---|
| Login nodes | x86_64, no GPU. Only for editing, `git` and submitting jobs |
| GPU nodes `gn001–gn078` | **aarch64 (ARM)** with NVIDIA GH200 (about 96 GB GPU memory usable), driver 580 / CUDA 13.0 |
| GPU partitions | `gpu_short` (≤ 1 day), `gpu_medium` (≤ 2 days), `gpu_long` (≤ 4 days) |
| Software | Python from environment modules (`module load ...`); no Docker; GPU nodes have internet access |

Because the login and GPU nodes have **different CPU architectures**, a Python environment
built on the login node does not work on a GPU node. Build it on a GPU node (step 2).

## 1. Get the code

On the login node, for a **public** repository:

```bash
cd ~
git clone https://github.com/ai4os/arena-fl-netmon.git
```

### If the repository is private

Perun needs a credential to read a private repository. A simple, safe option is a
**read-only deploy key**: an SSH key that is created on Perun, never leaves it, and gives read
access to this one repository only. Adding it needs admin rights on the repository (or ask an
admin to add it).

1. Create the key on Perun (no passphrase, so jobs and scripts can use it without an agent):

   ```bash
   ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_arena_fl_netmon -C "perun-arena-fl-netmon" -N ""
   cat ~/.ssh/id_ed25519_arena_fl_netmon.pub
   ```

2. On GitHub, open the repository → **Settings → Deploy keys → Add deploy key**, paste the
   printed public key (the line starting with `ssh-ed25519`), and leave **Allow write access**
   unticked.

3. Tell SSH to use this key for this repository. A deploy key works for one repository only,
   so give it its own host alias instead of changing the settings for all of `github.com`:

   ```bash
   cat >> ~/.ssh/config <<'EOF'

   Host github-arena-fl-netmon
       HostName github.com
       User git
       IdentityFile ~/.ssh/id_ed25519_arena_fl_netmon
       IdentitiesOnly yes
   EOF
   chmod 600 ~/.ssh/config
   ```

4. Test and clone (use the alias in place of `github.com`):

   ```bash
   ssh -T github-arena-fl-netmon  # expect: "Hi ai4os/arena-fl-netmon! You've successfully authenticated ..."
   cd ~
   git clone git@github-arena-fl-netmon:ai4os/arena-fl-netmon.git
   ```

   The first connection asks you to confirm GitHub's host key. GitHub publishes its key
   fingerprints at
   <https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/githubs-ssh-key-fingerprints>;
   the ED25519 one is `SHA256:+DiY3wvvV6TuJJhbpZisF/zLDA0zPMSvHdkr4UvCOqU`.

Later updates: `cd ~/arena-fl-netmon && git pull`. The key is read-only, so push changes from your
own computer, not from Perun.

## 2. Build the Python environment (once, on a GPU node)

Start an interactive session on a GPU node (ask for CPU cores with `-c`; without it you may get
only one core):

```bash
srun -A <account> -p gpu_short -N1 -G1 -c 16 -t 01:00:00 --pty /bin/bash
```

When the prompt shows a GPU node (`gnXXX`), create a virtual environment outside the repository
and install PyTorch and the project:

```bash
module load Python/3.12.3-GCCcore-13.3.0
python -m venv ~/venvs/fl-netmon-gpu
source ~/venvs/fl-netmon-gpu/bin/activate
python -m pip install --upgrade pip
python -m pip install torch                 # CUDA build for aarch64, about 3.3 GB
python -m pip install -e "$HOME/arena-fl-netmon[dev]"   # [dev] adds pytest for the quick checks
python -c "import torch, flwr; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), flwr.__version__)"
cd ~/arena-fl-netmon && python -m fl_netmon.download   # datasets into data/ (about 24 MB)
python -m pytest tests -q                   # optional quick checks, expect "11 passed"
exit                                        # leave the node, free the GPU
```

Expected output of the check: a `+cu1xx` torch version, `True`, `NVIDIA GH200 120GB`, `1.30.0`.

Notes:

- On aarch64, a plain `pip install torch` installs a CUDA build (no extra index URL). The download
  was slow in our tests (about 50 minutes); it is needed only once.
- Use the same `module load` line whenever you use this environment (the Slurm script does it).
- The download step is optional: every job downloads missing datasets itself (GPU nodes have
  internet access).
- After `git pull`, re-run `pip install -e ~/arena-fl-netmon` only if dependencies in `pyproject.toml`
  changed. Code changes are picked up automatically.

## 3. Submit a job

From the repository root on the login node:

```bash
cd ~/arena-fl-netmon
mkdir -p logs                                          # Slurm needs this folder to exist
sbatch -A <account> slurm/run_gpu.sbatch               # 3 clients, defaults from pyproject.toml
```

More examples:

```bash
sbatch -A <account> slurm/run_gpu.sbatch "num-server-rounds=30 seed=1"   # run-config overrides
sbatch -A <account> slurm/run_gpu.sbatch "dataset='household-power' num-server-rounds=30"
NUM_CLIENTS=6 sbatch -A <account> slurm/run_gpu.sbatch "num-server-rounds=30"
VENV=/path/to/other/venv sbatch -A <account> slurm/run_gpu.sbatch
```

`-A` on the command line overrides the `#SBATCH -A` line in the script; you can also edit that
line once. The script asks for 1 GPU, 16 cores and 30 minutes on `gpu_short`; change the
`#SBATCH` lines (or pass e.g. `-t 02:00:00` to `sbatch`) for longer runs.

### What the script does

1. Loads the Python module and activates the venv (`$VENV`, default `~/venvs/fl-netmon-gpu`).
2. Sets `FLWR_HOME` to a job-specific temporary folder, so the local Flower SuperLink belongs to
   this job only.
3. Prints the GPU and the torch / Flower versions.
4. Downloads the datasets into `data/` if they are missing (`python -m fl_netmon.download`).
5. Runs `flwr run . local --stream` with `device='cuda'`, the absolute data and output directories,
   `num-clients=$NUM_CLIENTS`, and a federation config in which all clients share the one GPU
   (`client-resources-num-gpus = 1/NUM_CLIENTS`) and the job's cores.
6. Prints the run status, copies the SuperLink log to `logs/superlink_<jobid>.log`, and exits
   with an error if the run wrote no `history.json`. (`flwr run` itself exits with 0 even when
   the run fails, so the script checks the result.)

## 4. Follow the job and read the results

```bash
squeue -u $USER                          # PD = pending, R = running
tail -f logs/fl-netmon_<jobid>.out       # live log; Ctrl+C stops watching, not the job
scancel <jobid>                          # cancel a job
seff <jobid>                             # CPU / memory efficiency after the job finished
```

A successful log ends with

```
== run status:
    "status": "finished:completed",
== result: /home/<user>/arena-fl-netmon/outputs/network_monitoring_fl_fedavg_.../history.json
== done <date>
```

and shows `device=cuda` for the server and `Received 3 results and 0 failures` for every round.
Results are in `outputs/<experiment>/` (see [configuration.md](configuration.md#outputs)).

Timing in our tests (3 clients, network monitoring): the first round takes about 40 s (start-up
of the simulation), the following rounds well under a second each. Household power has about
6.5 times more training windows, so its rounds take correspondingly longer. Waiting time in the queue was usually a minute
or two.

## 5. Run interactively (for debugging)

For quick tests you can also run the simulation by hand in an interactive GPU session and
watch the output directly. Use the batch script for real experiments: an interactive session
keeps the GPU (and uses your allocation) until you `exit`, even while you do nothing.

```bash
srun -A <account> -p gpu_short -N1 -G1 -c 16 -t 01:00:00 --pty /bin/bash
```

On the GPU node:

```bash
module load Python/3.12.3-GCCcore-13.3.0
source ~/venvs/fl-netmon-gpu/bin/activate     # needed: flwr starts flower-superlink from PATH
cd ~/arena-fl-netmon
mkdir -p logs
export FLWR_HOME="${TMPDIR:-/tmp}/flwr_interactive_$USER"   # own Flower state, not shared with jobs
python -m fl_netmon.download                                  # datasets into data/ if missing

flwr run . local --stream \
  --run-config "device='cuda' num-clients=3 num-server-rounds=3 data-dir='$PWD/data' out-dir='$PWD/outputs'" \
  --federation-config "num-supernodes=3 client-resources-num-cpus=5 client-resources-num-gpus=0.3333 init-args-num-cpus=16 init-args-num-gpus=1"
```

- These are the same settings the Slurm script uses for 3 clients and 16 cores. For `N` clients
  set `num-clients=N`, `num-supernodes=N`, `client-resources-num-gpus` to about `1/N` and
  `client-resources-num-cpus` to about `16/N`.
- Without `client-resources-num-gpus` > 0 the clients get no GPU, and with `device='cuda'` the
  run stops with `torch sees no GPU`.
- `flwr run` starts a local SuperLink that keeps running in the background and is reused by the
  next `flwr run` in the same session, so later runs start faster.
- Useful while testing: `nvidia-smi` (GPU use), `flwr ls local` (list runs and their status),
  `python -m pytest tests -q` (quick checks, about 20 s).
- When you are done, leave the node with `exit` so the GPU is freed.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| job ends at once and no log file appears | Slurm could not write the log: create the folder first, `mkdir -p logs` |
| `Unable to launch flower-superlink` | the venv is not active; the script activates it, check `$VENV` |
| torch or other packages fail to load on the GPU node | the venv was probably built on the login node (x86). Rebuild it on a GPU node (step 2) |
| `device='cuda' requested but torch sees no GPU` | the job got no GPU (check `-G1`) or the clients got no GPU share (check `client-resources-num-gpus`) |
| download fails (`URLError`, timeout) | no internet on that node. Download elsewhere (`python -m fl_netmon.download`) and copy the files into `data/` |
| `Checksum mismatch for <dataset>` | the file at the source changed; the run stops instead of using different data. Report it to the maintainers |
| `== ERROR: this job wrote no history.json` | the run failed; read `logs/superlink_<jobid>.log` (the script prints its last lines) |
| job stays `PD` for a long time | `squeue -u $USER --start` shows the estimated start; if the project's allocation is used up, jobs stay pending |

Harmless messages in the log: a Ray `FutureWarning` about an accelerator environment variable,
`Failed to establish connection to the metrics exporter agent`, `Manually terminating
ClientAppActor` at the end, and a Flower "update available" notice.
