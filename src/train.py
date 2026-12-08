"""Training and experiment orchestration for the SDCN project.

Implement training routines and experiment configuration in this module.
"""

from __future__ import annotations  # "X | Y" hints on Python 3.9

import numpy as np
import torch
from torch import Tensor

from .model import AutoEncoder, reconstruction_loss


def pretrain_ae(
    model: AutoEncoder,
    x: np.ndarray | Tensor,
    epochs: int = 30,
    lr: float = 1e-3,
    batch_size: int = 256,
    device: str | None = None,
) -> list[float]:
    """Pretrain the autoencoder on the reconstruction loss with Adam.

    Seed torch before building the model to make a run reproducible.

    Args:
        model: Autoencoder, updated in place and left in eval mode on `device`.
        x: Dense feature matrix of shape (N, d).
        epochs: Passes over the data (paper: 30).
        lr: Adam learning rate (paper: 1e-3).
        batch_size: Mini-batch size (paper: 256).
        device: Torch device; defaults to CUDA when available.

    Returns:
        Mean reconstruction loss of each epoch.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    model.to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for _ in range(epochs):
        total = 0.0
        for index in torch.randperm(len(x), device=device).split(batch_size):
            batch = x[index]
            x_hat, _ = model(batch)
            loss = reconstruction_loss(batch, x_hat)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        history.append(total / len(x))
    model.eval()
    return history
