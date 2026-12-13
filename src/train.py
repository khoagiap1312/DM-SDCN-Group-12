"""Training and experiment orchestration for the SDCN project.

Implement training routines and experiment configuration in this module.
"""

from __future__ import annotations  # "X | Y" hints on Python 3.9

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch import Tensor
from torch.nn import functional as F

from .model import SDCN, AutoEncoder, reconstruction_loss


def target_distribution(q: Tensor) -> Tensor:
    """Sharpened target distribution P (paper Eq. 12).

    Args:
        q: Soft assignments of shape (N, K).

    Returns:
        P of shape (N, K), detached from the graph of q.
    """
    q = q.detach()
    weight = q.pow(2) / q.sum(0)
    return weight / weight.sum(1, keepdim=True)


def train_sdcn(
    model: SDCN,
    x: np.ndarray | Tensor,
    adj: Tensor,
    alpha: float = 0.1,
    beta: float = 0.01,
    epochs: int = 200,
    lr: float = 1e-3,
    device: str | None = None,
    recon_loss_mode: str = "mse",
) -> dict:
    """Train SDCN full batch (paper Algorithm 1, Eq. 15).

    `model.ae` should already be pretrained with `pretrain_ae`. The centres are
    initialised here with K-means (20 restarts) on its latent codes.

    Args:
        model: SDCN, updated in place.
        x: Dense features of shape (N, d).
        adj: Normalised sparse adjacency (N, N).
        alpha: Weight of KL(P||Q).
        beta: Weight of KL(P||Z).
        epochs: Full-graph updates (paper: 200 for KNN graphs, 50 otherwise).
        lr: Adam learning rate.
        device: Torch device; defaults to CUDA when available.
        recon_loss_mode: Scale of L_res. "mse" (default, as in the authors' code)
            averages over N*d; "paper" is Eq. 5, ||X - X_hat||_F^2 / (2N).
            Pretraining always uses Eq. 5.

    Returns:
        "pred_z" (SDCN labels) and "pred_q" (SDCN_Q labels) as numpy arrays,
        and "history", one dict of losses per epoch.
    """
    if recon_loss_mode not in {"mse", "paper"}:
        raise ValueError(f"recon_loss_mode must be 'mse' or 'paper', got '{recon_loss_mode}'")
    recon_loss = F.mse_loss if recon_loss_mode == "mse" else reconstruction_loss
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    adj = adj.to(device)
    model.to(device)

    with torch.no_grad():
        latent = model.ae(x)[1][-1]
        # drawn from torch's generator, so torch.manual_seed fixes K-means too
        seed = int(torch.randint(2**31 - 1, (1,)))
        kmeans = KMeans(len(model.mu), n_init=20, random_state=seed)
        kmeans.fit(latent.cpu().numpy())
        model.mu.copy_(torch.as_tensor(kmeans.cluster_centers_))

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    model.train()
    for _ in range(epochs):
        x_hat, q, z = model(x, adj)
        p = target_distribution(q)
        res = recon_loss(x, x_hat)
        # "batchmean": summed over clusters, averaged over samples, like Eq. 13
        clu = F.kl_div(q.clamp_min(1e-12).log(), p, reduction="batchmean")
        gcn = F.kl_div(z.clamp_min(1e-12).log(), p, reduction="batchmean")
        loss = res + alpha * clu + beta * gcn
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(
            {"loss": loss.item(), "res": res.item(), "clu": clu.item(), "gcn": gcn.item()}
        )

    model.eval()
    with torch.no_grad():
        _, q, z = model(x, adj)
    return {
        "pred_z": z.argmax(1).cpu().numpy(),
        "pred_q": q.argmax(1).cpu().numpy(),
        "history": history,
    }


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
