"""fl-netmon ServerApp: FedAvg over GRU clients with centralized evaluation on the test split.

Each round: all `num-clients` clients train locally for `local-epochs` on their own partition and
send back their weights; the server averages them weighted by the number of training examples
(FedAvg) and evaluates the new global model on the full test split. Clients also report loss on
their local validation split (`fraction-evaluate`).
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from fl_netmon.dataset import load_test
from fl_netmon.model import GRUForecaster
from fl_netmon.task import evaluate as evaluate_model
from fl_netmon.task import get_device, set_global_seed

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    cfg = context.run_config
    seed = int(cfg["seed"])
    num_rounds = int(cfg["num-server-rounds"])
    num_clients = int(cfg["num-clients"])
    set_global_seed(seed)

    device = get_device(str(cfg["device"]))
    dataset = str(cfg["dataset"])
    x_test, y_test = load_test(dataset, str(cfg["data-dir"]))

    exp_name = (
        f"{dataset.replace('-', '_')}_fl_fedavg_iid_clients_{num_clients}_rounds_{num_rounds}_seed_{seed}_"
        f"{datetime.now():%Y%m%d-%H%M%S}"
    )
    out_dir = Path(str(cfg["out-dir"])).expanduser().resolve() / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[fl-netmon] dataset={dataset}, server device={device}, outputs -> {out_dir}", flush=True)

    model = GRUForecaster(n_features=x_test.shape[-1])
    initial_arrays = ArrayRecord(model.state_dict())

    # Wait for all `num-clients` clients before every round, so each round uses the same clients
    # (full participation). num-clients must equal the federation's num-supernodes.
    fraction_evaluate = float(cfg["fraction-evaluate"])
    strategy = FedAvg(
        fraction_train=float(cfg["fraction-train"]),
        fraction_evaluate=fraction_evaluate,
        min_train_nodes=num_clients,
        min_evaluate_nodes=num_clients if fraction_evaluate > 0 else 0,
        min_available_nodes=num_clients,
    )

    round_start = {"t": time.perf_counter()}
    server_eval: dict[int, dict[str, float]] = {}

    def central_evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        """Evaluate the global model on the full test split (round 0 = initial model)."""
        model.load_state_dict(arrays.to_torch_state_dict())
        res = evaluate_model(
            model, x_test, y_test, batch_size=int(cfg["batch-size"]), device=device
        )
        now = time.perf_counter()
        metrics = {"test_loss": res["mse"], "test_mae": res["mae"]}
        if server_round > 0:
            metrics["round_time_s"] = now - round_start["t"]
        round_start["t"] = now
        server_eval[server_round] = metrics
        print(f"[fl-netmon] round {server_round}: {metrics}", flush=True)
        return MetricRecord(metrics)

    result = strategy.start(
        grid=grid,
        initial_arrays=initial_arrays,
        train_config=ConfigRecord({"lr": float(cfg["learning-rate"])}),
        num_rounds=num_rounds,
        evaluate_fn=central_evaluate,
    )

    # Save the final global model and all metrics.
    torch.save(result.arrays.to_torch_state_dict(), out_dir / "final_model.pt")
    history = {
        "config": {k: v for k, v in cfg.items()},
        "server_eval": server_eval,
        "client_train": _to_plain(result.train_metrics_clientapp),
        "client_eval": _to_plain(result.evaluate_metrics_clientapp),
    }
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"[fl-netmon] saved final model + history.json in {out_dir}", flush=True)


def _to_plain(per_round) -> dict[int, dict[str, float]]:
    return {int(r): {k: float(v) for k, v in m.items()} for r, m in per_round.items()}
