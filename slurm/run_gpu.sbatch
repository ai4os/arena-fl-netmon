#!/bin/bash
# Flower simulation of arena-fl-netmon on 1 GPU of a Perun GH200 node.
#
# Submit from the repo root:   sbatch slurm/run_gpu.sbatch
# Extra run-config overrides:  sbatch slurm/run_gpu.sbatch "num-server-rounds=30 seed=1"
# Other dataset:               sbatch slurm/run_gpu.sbatch "dataset='household-power'"
# Number of clients:           NUM_CLIENTS=6 sbatch slurm/run_gpu.sbatch
# Other Slurm account:         sbatch -A <account> slurm/run_gpu.sbatch   (overrides the -A line below)
# Other venv location:         VENV=/path/to/venv sbatch slurm/run_gpu.sbatch
#
#SBATCH -J fl-netmon
#SBATCH -A p2622-26-t
#SBATCH -p gpu_short
#SBATCH -N 1
#SBATCH -G 1
#SBATCH -c 16
#SBATCH -t 00:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.out

set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO_DIR"

module load Python/3.12.3-GCCcore-13.3.0
VENV="${VENV:-$HOME/venvs/fl-netmon-gpu}"
source "$VENV/bin/activate"   # must be built on a GPU node (aarch64), see docs/perun.md

# Flower home per job: the local SuperLink that `flwr run` starts lives (and dies) with this job,
# and two jobs never share its state.
export FLWR_HOME="${TMPDIR:-/tmp}/flwr_${SLURM_JOB_ID:-manual}"
mkdir -p "$FLWR_HOME"
export RAY_DISABLE_DOCKER_CPU_WARNING=1

NUM_CLIENTS="${NUM_CLIENTS:-3}"
# All clients share the one GPU: Ray only gives a ClientApp a GPU if num-gpus > 0.
GPU_PER_CLIENT="$(python -c "print(round(1.0 / ${NUM_CLIENTS}, 4))")"
CPUS="${SLURM_CPUS_PER_TASK:-16}"
CPU_PER_CLIENT=$(( CPUS / NUM_CLIENTS > 0 ? CPUS / NUM_CLIENTS : 1 ))

echo "== job ${SLURM_JOB_ID:-manual} on $(hostname), $(date)"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
python -c "import torch, flwr; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| flwr', flwr.__version__)"
echo "== clients=$NUM_CLIENTS gpu/client=$GPU_PER_CLIENT cpu/client=$CPU_PER_CLIENT"

# Download the datasets into data/ if missing (GPU nodes have internet). Done here once, so the
# Flower processes do not all try to download at the same time.
python -m fl_netmon.download --data-dir "$REPO_DIR/data"

JOB_TAG="${SLURM_JOB_ID:-manual}"
STAMP="$REPO_DIR/logs/.start_${JOB_TAG}"
mkdir -p "$REPO_DIR/logs" && touch "$STAMP"

# `flwr run --stream` exits 0 even when the run fails, so the result is checked below.
set +e
flwr run . local --stream \
  --run-config "device='cuda' num-clients=$NUM_CLIENTS data-dir='$REPO_DIR/data' out-dir='$REPO_DIR/outputs' ${1:-}" \
  --federation-config "num-supernodes=$NUM_CLIENTS client-resources-num-cpus=$CPU_PER_CLIENT client-resources-num-gpus=$GPU_PER_CLIENT init-args-num-cpus=$CPUS init-args-num-gpus=1"
set -e

# Run status as the SuperLink sees it (finished:completed / finished:failed + reason).
echo "== run status:"
flwr ls local --limit 1 --format json | grep -E '"(run-id|status|status-details|elapsed)"' || true
# Keep the SuperLink log: $FLWR_HOME is node-local and disappears with the job.
cp "$FLWR_HOME/local-superlink/superlink.log" "$REPO_DIR/logs/superlink_${JOB_TAG}.log" 2>/dev/null || true

RESULT=$(find "$REPO_DIR/outputs" -name history.json -newer "$STAMP" 2>/dev/null | head -1)
rm -f "$STAMP"
if [ -z "$RESULT" ]; then
  echo "== ERROR: this job wrote no history.json. SuperLink log: logs/superlink_${JOB_TAG}.log (last lines below)"
  tail -n 40 "$REPO_DIR/logs/superlink_${JOB_TAG}.log" 2>/dev/null || true
  exit 1
fi
echo "== result: $RESULT"
echo "== done $(date)"
