"""GRU forecaster for one-step-ahead prediction of the two traffic features.

    input (batch, 24, 2)
    GRU(16) -> Dropout(0.10)
    GRU(80) -> Dropout(0.05)
    GRU(40) -> Dropout(0.25)
    GRU(96) -> Dropout(0.20) -> last time step
    Linear(2) -> sigmoid

79,058 parameters. Initialisation: Glorot-uniform input weights and linear weights, orthogonal
recurrent weights, zero biases.
"""

from __future__ import annotations

import torch
from torch import nn

GRU_UNITS = (16, 80, 40, 96)
DROPOUTS = (0.1, 0.05, 0.25, 0.2)


class GRUForecaster(nn.Module):
    def __init__(self, n_features: int = 2) -> None:
        super().__init__()
        self.grus = nn.ModuleList()
        self.drops = nn.ModuleList()
        in_size = n_features
        for units, p in zip(GRU_UNITS, DROPOUTS):
            self.grus.append(nn.GRU(in_size, units, batch_first=True))
            self.drops.append(nn.Dropout(p))
            in_size = units
        self.head = nn.Linear(in_size, n_features)
        self._init_weights()

    def _init_weights(self) -> None:
        for gru in self.grus:
            for name, param in gru.named_parameters():
                if name.startswith("weight_ih"):
                    nn.init.xavier_uniform_(param)
                elif name.startswith("weight_hh"):
                    nn.init.orthogonal_(param)
                elif name.startswith("bias"):
                    nn.init.zeros_(param)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for gru, drop in zip(self.grus, self.drops):
            h, _ = gru(h)
            h = drop(h)
        # Predict from the output of the last GRU at the last time step.
        return torch.sigmoid(self.head(h[:, -1, :]))
