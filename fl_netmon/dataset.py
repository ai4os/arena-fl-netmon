"""Datasets: download, loading, preprocessing, windowing and IID partitioning.

Two time-series datasets with the same task (predict the next value of 2 features from the last
24 steps) and the same output format, so the model and the FL code are shared:

network-monitoring  2 traffic counters every 10 minutes (5,307 steps)
    1. read the TSV, index = `ts`, keep `http_count_uid_in` and `ssl_count_uid_in`
    2. time interpolation of missing values
    3. chronological 80/20 train/test split (no shuffling)
    4. values < 0 -> 1
    5. MinMax(0, 1) fit on train only; on train, values <= 0 -> 1e-3
    6. STL decomposition (period 24) per feature, train and test separately
    7. http = trend + seasonal + resid, ssl = trend + seasonal (residual of ssl dropped)

household-power  electric power of one household, every minute (2,075,259 steps)
    1. read the text file (`?` = missing), index = Date + Time,
       keep `Global_active_power` and `Global_reactive_power`
    2. hourly mean (34,589 steps), time interpolation of missing values
    3. chronological 80/20 train/test split (no shuffling)
    4. MinMax(0, 1) fit on train only; on train, values <= 0 -> 1e-3

Both, then:
    sliding windows: x[i] = series[i:i+24], y[i] = series[i+24]
    KFold(n_clients, shuffle=True, random_state=seed) over the train windows; client i gets fold i
    per client: first 90 % = local train, last 10 % = local validation

The data files are not part of the repository. They are downloaded from their public sources
into the data directory on first use (or with `python -m fl_netmon.download`).
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.seasonal import STL

TRAIN_SPLIT = 0.8
SEQUENCE_LEN = 24  # also the STL period (network-monitoring)
LOCAL_TRAIN_SPLIT = 0.9

# Arrays: x has shape (n, SEQUENCE_LEN, n_features), y has shape (n, n_features).
Windows = tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class DatasetSource:
    file: str  # file name in the data directory
    url: str  # direct download link
    sha256: str  # of the downloaded file
    page: str  # human-readable source page


DATASETS: dict[str, DatasetSource] = {
    "network-monitoring": DatasetSource(
        file="buffer_2021-04-15_2021-05-26.tsv",
        url=(
            "https://raw.githubusercontent.com/privacy-security/aiops/main/tools/kafka-services/"
            "mods_models/scrapbook_code/buffer_2021-04-15_2021-05-26.tsv"
        ),
        sha256="2173091502cc8032fcacb1ca90c9ad1ff2e04426d7f5abd165f96b581a8fc776",
        page="https://github.com/privacy-security/aiops",
    ),
    "household-power": DatasetSource(
        file="household_power_consumption.zip",
        url=(
            "https://archive.ics.uci.edu/static/public/235/"
            "individual+household+electric+power+consumption.zip"
        ),
        sha256="9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff",
        page="https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption",
    ),
}

NETMON_FEATURES = ("http_count_uid_in", "ssl_count_uid_in")
HOUSEHOLD_FEATURES = ("Global_active_power", "Global_reactive_power")


# ---------------------------------------------------------------------------------------------
# Files and download
# ---------------------------------------------------------------------------------------------
def resolve_data_dir(data_dir: str = "") -> Path:
    """Data directory: run config `data-dir`, else env `FL_NETMON_DATA_DIR`, else ./data.

    Note: in a Flower simulation, ./data is relative to the working directory of the Flower
    processes (where the local SuperLink was started), normally the repository root.
    """
    d = data_dir or os.environ.get("FL_NETMON_DATA_DIR", "") or "data"
    return Path(d).expanduser().resolve()


def _check_name(name: str) -> DatasetSource:
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}. Choose one of: {', '.join(DATASETS)}")
    return DATASETS[name]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name: str, data_dir: str = "", force: bool = False) -> Path:
    """Download dataset `name` into the data directory (if missing) and return its path.

    The file is written under a temporary name and renamed when complete and verified, so
    several processes may call this at the same time without seeing a partial file.
    """
    src = _check_name(name)
    target = resolve_data_dir(data_dir) / src.file
    if target.is_file() and not force:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.part")
    print(f"[fl-netmon] downloading {name} from {src.url}", flush=True)
    try:
        with urllib.request.urlopen(src.url, timeout=120) as resp, open(tmp, "wb") as out:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
        digest = _sha256(tmp)
        if digest != src.sha256:
            raise RuntimeError(
                f"Checksum mismatch for {name}: got {digest}, expected {src.sha256}. "
                f"The file at {src.url} may have changed."
            )
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"[fl-netmon] saved {target}", flush=True)
    return target


# ---------------------------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------------------------
def _minmax(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale to [0, 1] with a scaler fit on train only; on train, values <= 0 become 1e-3."""
    scaler = MinMaxScaler(feature_range=(0, 1))
    train_n = scaler.fit_transform(train)
    train_n = np.where(train_n <= 0, 1e-3, train_n)
    return train_n, scaler.transform(test)


def _stl_recombine(df: pd.DataFrame) -> np.ndarray:
    """STL-decompose each feature and recombine (http keeps the residual, ssl drops it)."""
    cols = []
    for name in NETMON_FEATURES:
        res = STL(df[name], period=SEQUENCE_LEN).fit()
        if name == "http_count_uid_in":
            cols.append(res.trend + res.seasonal + res.resid)
        else:  # ssl_count_uid_in
            cols.append(res.trend + res.seasonal)
    return np.stack([np.asarray(c) for c in cols], axis=1)


def preprocess_network_monitoring(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Raw TSV table -> (train_series, test_series), each of shape (steps, 2), in [0, 1]."""
    df = df.set_index("ts")
    df.index = pd.to_datetime(df.index)
    df = df[list(NETMON_FEATURES)].interpolate(method="time")

    train_size = int(len(df) * TRAIN_SPLIT)
    train = df[:train_size].values.astype("float32")
    test = df[train_size:].values.astype("float32")
    # negative values -> 1, then scale
    train_n, test_n = _minmax(np.where(train < 0, 1.0, train), np.where(test < 0, 1.0, test))

    train_df = pd.DataFrame(train_n, columns=NETMON_FEATURES, index=df.index[:train_size])
    test_df = pd.DataFrame(test_n, columns=NETMON_FEATURES, index=df.index[train_size:])
    return _stl_recombine(train_df), _stl_recombine(test_df)


def preprocess_household_power(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Raw minute table (Date, Time, ... columns) -> (train_series, test_series), shape (steps, 2)."""
    index = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str),
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )
    df = df.set_index(index)
    df = df[list(HOUSEHOLD_FEATURES)].apply(pd.to_numeric, errors="coerce")
    df = df[~df.index.isna()].sort_index()
    df = df.resample("60min").mean().interpolate(method="time").dropna()

    values = df.values.astype("float32")
    train_size = int(len(values) * TRAIN_SPLIT)
    return _minmax(values[:train_size], values[train_size:])


def make_windows(series: np.ndarray, length: int = SEQUENCE_LEN) -> Windows:
    """One-step-ahead windows (stride 1)."""
    n = len(series) - length
    idx = np.arange(length)[None, :] + np.arange(n)[:, None]
    x = series[idx]
    y = series[length:]
    return x.astype(np.float32), y.astype(np.float32)


# ---------------------------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------------------------
@lru_cache(maxsize=4)
def load_windows(name: str, data_dir: str = "") -> tuple[Windows, Windows]:
    """Return ((x_train, y_train), (x_test, y_test)) before partitioning. Cached per process."""
    _check_name(name)
    path = download(name, data_dir)  # no-op if the file is already there
    if name == "network-monitoring":
        train, test = preprocess_network_monitoring(pd.read_csv(path, sep="\t"))
    else:  # household-power: pandas reads the single file inside the zip
        raw = pd.read_csv(path, sep=";", na_values=["?"], low_memory=False, compression="zip")
        train, test = preprocess_household_power(raw)
    return make_windows(train), make_windows(test)


def load_partition(
    name: str, partition_id: int, num_partitions: int, seed: int, data_dir: str = ""
) -> tuple[Windows, Windows]:
    """Return (local_train, local_val) windows for one client."""
    (x, y), _ = load_windows(name, data_dir)
    if num_partitions <= 1:
        px, py = x, y
    else:
        kf = KFold(n_splits=num_partitions, shuffle=True, random_state=seed)
        _, idx = list(kf.split(x))[partition_id]
        px, py = x[idx], y[idx]
    split = int(len(px) * LOCAL_TRAIN_SPLIT)
    return (px[:split], py[:split]), (px[split:], py[split:])


def load_test(name: str, data_dir: str = "") -> Windows:
    """Return the full test windows (used for centralized evaluation on the server)."""
    _, test = load_windows(name, data_dir)
    return test
