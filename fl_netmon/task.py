"""Training / evaluation loops and small helpers shared by the client and server apps."""

from __future__ import annotations

import os
import random

import numpy as np
import torch
from torch import nn


def set_global_seed(seed: int) -> None:
    """Seed python, numpy and torch (weight init, dropout, shuffling)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(name: str = "auto") -> torch.device:
    """`auto` = CUDA if visible, else CPU. `cuda` fails loudly if no GPU is visible."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "device='cuda' requested but torch sees no GPU. In a Flower simulation the "
            "ClientApps only see a GPU if the federation gives them `num-gpus` > 0."
        )
    return torch.device(name)


def _loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int):
    ds = torch.utils.data.TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    gen = torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=gen)


def train(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int,
) -> float:
    """Local training with Adam + MSE (a fresh optimizer every round).

    Returns the mean training loss of the last epoch.
    """
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    loader = _loader(x, y, batch_size, shuffle=True, seed=seed)
    epoch_loss = float("nan")
    for _ in range(epochs):
        total, n = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
            n += len(xb)
        epoch_loss = total / max(n, 1)
    return epoch_loss


@torch.no_grad()
def evaluate(
    model: nn.Module, x: np.ndarray, y: np.ndarray, *, batch_size: int, device: torch.device
) -> dict[str, float]:
    """Return MSE (= loss) and MAE, averaged over all samples and both features."""
    model.to(device).eval()
    sq, ab, n = 0.0, 0.0, 0
    for xb, yb in _loader(x, y, batch_size, shuffle=False, seed=0):
        xb, yb = xb.to(device), yb.to(device)
        diff = model(xb) - yb
        sq += diff.pow(2).sum().item()
        ab += diff.abs().sum().item()
        n += diff.numel()
    return {"mse": sq / max(n, 1), "mae": ab / max(n, 1)}
