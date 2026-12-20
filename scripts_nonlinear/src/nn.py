"""
Neural network heads for feature-based continual learning experiments.

This module keeps model construction separate from training loops so we can
reuse the same heads with different optimizers or protocols.
"""

from typing import Optional

import torch
import torch.nn as nn


class DenseSoftmaxHead(nn.Module):
    """Dense classifier on top of frozen backbone features.

    - If hidden_dim is None or <= 0: one-layer linear head.
    - Otherwise: two-layer MLP (Linear -> ReLU -> Linear).

    The forward pass returns class probabilities via softmax so it can be
    trained directly with MSE against one-hot targets.
    """

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: Optional[int] = None):
        super().__init__()
        if hidden_dim is None or hidden_dim <= 0:
            self.backbone_head = nn.Linear(input_dim, output_dim)
        else:
            self.backbone_head = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, output_dim),
            )

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits before softmax."""
        return self.backbone_head(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return softmax probabilities."""
        return torch.softmax(self.logits(x), dim=1)


def build_dense_softmax_head(
    input_dim: int,
    output_dim: int,
    hidden_dim: Optional[int] = None,
) -> DenseSoftmaxHead:
    """Factory function for a 1-layer or 2-layer dense softmax head."""
    return DenseSoftmaxHead(
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_dim=hidden_dim,
    )
