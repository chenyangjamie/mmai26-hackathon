"""Minimal pykale compatibility shim for Python 3.13+.

Provides FCNet and Concat with the same interface as:
    kale.embed.nn.FCNet
    kale.embed.multimodal_fusion.Concat

Used when pykale is unavailable (pykale 0.2.0 requires Python <3.13).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FCNet(nn.Module):
    """Fully-connected network matching the pykale FCNet interface.

    Args:
        layer_sizes: list of ints [in, hidden..., out]
        activation:  activation name (ReLU, GELU, Tanh, …)
        dropout:     dropout probability applied after each hidden layer
    """

    def __init__(self, layer_sizes: list[int], activation: str = "ReLU", dropout: float = 0.0):
        super().__init__()
        act_cls = getattr(nn, activation, nn.ReLU)
        layers: list[nn.Module] = []
        for i in range(len(layer_sizes) - 1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
            if i < len(layer_sizes) - 2:
                layers.append(act_cls())
                if dropout > 0.0:
                    layers.append(nn.Dropout(dropout))
        self.main = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.main(x)


class Concat(nn.Module):
    """Concatenate a list of tensors along dim=1 (feature dimension)."""

    def forward(self, tensors: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat(tensors, dim=1)
