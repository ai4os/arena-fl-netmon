"""fl-netmon ClientApp: local GRU training on one IID partition of the chosen dataset.

`train`: load the global weights, train `local-epochs` epochs on the client's local train split,
return the new weights and the number of training examples (FedAvg weight).
`evaluate`: report MSE / MAE of the global model on the client's local validation split.
"""

from __future__ import annotations

import os
import warnings

from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from fl_netmon.dataset import load_partition
from fl_netmon.model import GRUForecaster
from fl_netmon.task import evaluate as evaluate_model
from fl_netmon.task import get_device, set_global_seed
from fl_netmon.task import train as train_model

os.environ.setdefault("RAY_DISABLE_DOCKER_CPU_WARNING", "1")
warnings.filterwarnings("ignore", category=UserWarning)

app = ClientApp()


def _setup(msg: Message, context: Context):
    cfg = context.run_config
    partition_id = int(context.node_config["partition-id"])
    num_partitions = int(context.node_config["num-partitions"])
    seed = int(cfg["seed"])
    server_round = int(msg.content["config"].get("server-round", 0))
    # Different but reproducible stream per (seed, client, round): init is overwritten by
    # the global weights anyway; this drives dropout and batch shuffling.
    set_global_seed(seed * 1_000_003 + partition_id * 1_009 + server_round)

    train_set, val_set = load_partition(
        str(cfg["dataset"]), partition_id, num_partitions, seed, str(cfg["data-dir"])
    )
    model = GRUForecaster(n_features=train_set[0].shape[-1])
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = get_device(str(cfg["device"]))
    return cfg, partition_id, server_round, train_set, val_set, model, device


@app.train()
def train(msg: Message, context: Context) -> Message:
    cfg, partition_id, server_round, (x_tr, y_tr), _, model, device = _setup(msg, context)

    train_loss = train_model(
        model,
        x_tr,
        y_tr,
        epochs=int(cfg["local-epochs"]),
        batch_size=int(cfg["batch-size"]),
        lr=float(msg.content["config"]["lr"]),
        device=device,
        seed=server_round,
    )

    # Extension point: mechanisms that act on the client update (local - global weights),
    # e.g. clipping or noise for differential privacy, would go here.

    metrics = MetricRecord({"train_loss": train_loss, "num-examples": len(x_tr)})
    content = RecordDict(
        {"arrays": ArrayRecord(model.cpu().state_dict()), "metrics": metrics}
    )
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    cfg, _, _, _, (x_val, y_val), model, device = _setup(msg, context)
    res = evaluate_model(model, x_val, y_val, batch_size=int(cfg["batch-size"]), device=device)
    metrics = MetricRecord(
        {"val_loss": res["mse"], "val_mae": res["mae"], "num-examples": len(x_val)}
    )
    return Message(content=RecordDict({"metrics": metrics}), reply_to=msg)
