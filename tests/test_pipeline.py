"""Quick checks of the data pipelines, the model and one local training step (CPU, under a minute).

The datasets are downloaded into ./data on first use (about 24 MB).
"""

import numpy as np
import pandas as pd
import pytest
import torch

from fl_netmon.dataset import (
    DATASETS,
    SEQUENCE_LEN,
    load_partition,
    load_test,
    load_windows,
    make_windows,
    preprocess_household_power,
)
from fl_netmon.model import GRUForecaster
from fl_netmon.task import evaluate, set_global_seed, train


def test_make_windows():
    series = np.arange(30, dtype=np.float32).reshape(15, 2)
    x, y = make_windows(series, length=4)
    assert x.shape == (11, 4, 2) and y.shape == (11, 2)
    np.testing.assert_array_equal(x[0], series[0:4])
    np.testing.assert_array_equal(y[0], series[4])
    np.testing.assert_array_equal(y[-1], series[-1])


def test_household_preprocessing_on_synthetic_minutes():
    # 3 days of minute data, one missing value ("?" is read as NaN), constant within each hour
    t = pd.date_range("2007-01-01 00:00", periods=3 * 24 * 60, freq="min")
    hour = np.arange(len(t)) // 60
    raw = pd.DataFrame(
        {
            "Date": t.strftime("%d/%m/%Y"),
            "Time": t.strftime("%H:%M:%S"),
            "Global_active_power": (hour % 24).astype(float),
            "Global_reactive_power": (hour % 24).astype(float) * 2,
            "Voltage": 240.0,
        }
    )
    raw.loc[5, "Global_active_power"] = np.nan
    train, test = preprocess_household_power(raw)
    assert len(train) + len(test) == 72 and len(train) == int(72 * 0.8)  # hourly
    assert train.shape[1] == 2 and train.min() > 0 and train.max() == pytest.approx(1.0)
    np.testing.assert_allclose(train[:, 0], train[:, 1], atol=1e-6)  # same shape after scaling


EXPECTED_WINDOWS = {"network-monitoring": (4221, 1038), "household-power": (27647, 6894)}


@pytest.mark.parametrize("name", list(DATASETS))
def test_window_counts(name):
    (x, y), (xt, yt) = load_windows(name)
    n_train, n_test = EXPECTED_WINDOWS[name]
    assert x.shape == (n_train, SEQUENCE_LEN, 2) and y.shape == (n_train, 2)
    assert xt.shape == (n_test, SEQUENCE_LEN, 2) and yt.shape == (n_test, 2)
    assert x.dtype == np.float32
    np.testing.assert_array_equal(load_test(name)[0], xt)


@pytest.mark.parametrize("name", list(DATASETS))
@pytest.mark.parametrize("num_clients", [3, 10])
def test_partitions_are_disjoint_and_cover_train(name, num_clients):
    (x, _), _ = load_windows(name)
    seen = []
    for i in range(num_clients):
        (x_tr, _), (x_val, _) = load_partition(name, i, num_clients, seed=0)
        assert len(x_tr) == int((len(x_tr) + len(x_val)) * 0.9)  # 90 % local train, 10 % val
        seen.append(np.concatenate([x_tr, x_val]))
    allx = np.concatenate(seen)
    assert len(allx) == len(x)
    # every window appears exactly once (compare as sorted byte rows)
    rows = lambda a: np.sort(a.reshape(len(a), -1).view(np.dtype((np.void, a[0].nbytes))), axis=0)
    np.testing.assert_array_equal(rows(allx), rows(x))


def test_model_parameter_count():
    model = GRUForecaster(n_features=2)
    assert sum(p.numel() for p in model.parameters()) == 79_058
    out = model(torch.zeros(5, SEQUENCE_LEN, 2))
    assert out.shape == (5, 2)
    assert torch.all((out > 0) & (out < 1))  # sigmoid output, data is MinMax-scaled to [0, 1]


def test_unknown_dataset_is_rejected():
    with pytest.raises(ValueError, match="Unknown dataset"):
        load_windows("no-such-dataset")


def test_one_local_epoch_reduces_training_loss():
    set_global_seed(0)
    (x, y), _ = load_partition("network-monitoring", 0, 3, seed=0)
    model = GRUForecaster(n_features=2)
    dev = torch.device("cpu")
    before = evaluate(model, x, y, batch_size=128, device=dev)["mse"]
    train(model, x, y, epochs=1, batch_size=128, lr=0.01, device=dev, seed=0)
    after = evaluate(model, x, y, batch_size=128, device=dev)["mse"]
    assert after < before
