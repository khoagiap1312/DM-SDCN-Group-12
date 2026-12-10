"""Model components for the SDCN project.

Implement the model from the paper and project experiments in this module.
Do not copy the authors' original source code.
Notation and pseudo-code: docs/pseudocode.md.
"""

from __future__ import annotations  # "X | Y" hints on Python 3.9

import torch
from torch import Tensor, nn


def _mlp(dims: list[int]) -> nn.ModuleList:
    return nn.ModuleList(nn.Linear(i, o) for i, o in zip(dims, dims[1:]))


def reconstruction_loss(x: Tensor, x_hat: Tensor) -> Tensor:
    """Reconstruction loss of the paper, Eq. 5: ||X - X_hat||_F^2 / (2N).

    Args:
        x: Input batch of shape (N, d).
        x_hat: Reconstruction of shape (N, d).

    Returns:
        Scalar loss, summed over features and averaged over samples.
    """
    return (x - x_hat).pow(2).sum() / (2 * len(x))


class AutoEncoder(nn.Module):
    """Fully connected autoencoder d-500-500-2000-10 with a mirrored decoder.

    ReLU follows every layer except the latent and the reconstruction layers,
    which stay linear so that they are not restricted to non-negative values.

    Args:
        input_dim: Number of input features d.
        hidden_dims: Encoder layer sizes d_1, ..., d_L.
    """

    def __init__(
        self, input_dim: int, hidden_dims: tuple[int, ...] = (500, 500, 2000, 10)
    ) -> None:
        super().__init__()
        dims = [input_dim, *hidden_dims]
        self.encoder = _mlp(dims)
        self.decoder = _mlp(dims[::-1])

    def forward(self, x: Tensor) -> tuple[Tensor, list[Tensor]]:
        """Encode and reconstruct a batch.

        Args:
            x: Input of shape (N, d).

        Returns:
            The reconstruction X_hat and the encoder outputs
            [H^(1), ..., H^(L)]; H^(L) is the latent representation.
        """
        hidden = []
        h = x
        for i, layer in enumerate(self.encoder):
            h = layer(h)
            if i < len(self.encoder) - 1:
                h = h.relu()
            hidden.append(h)
        for i, layer in enumerate(self.decoder):
            h = layer(h)
            if i < len(self.decoder) - 1:
                h = h.relu()
        return h, hidden


class GCNLayer(nn.Module):
    """Graph convolution A_hat H W (paper Eq. 8), without bias or activation.

    Args:
        in_dim: Input feature size.
        out_dim: Output feature size.
    """

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_dim, out_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, h: Tensor, adj: Tensor | None) -> Tensor:
        """Transform and propagate node representations.

        Args:
            h: Representations of shape (N, in_dim).
            adj: Normalised sparse adjacency (N, N), or None to skip propagation.

        Returns:
            Tensor of shape (N, out_dim).
        """
        support = h @ self.weight
        return support if adj is None else torch.sparse.mm(adj, support)


class SDCN(nn.Module):
    """Structural Deep Clustering Network.

    Args:
        input_dim: Number of input features d.
        n_clusters: Number of clusters K.
        eps: Delivery operator coefficient (paper Eq. 7).
        n_layers: Encoder layers delivered to the GCN, the "SDCN-L" of Table 3.
            The GCN is then d - hidden_dims[-n_layers:] - K.
        use_delivery: False gives the SDCN-w/o variant.
        use_gcn: False gives SDCN-MLP: same layers, no propagation on the graph.
        nu: Degrees of freedom of the Student t kernel (paper Eq. 11).
        hidden_dims: Encoder layer sizes.
    """

    def __init__(
        self,
        input_dim: int,
        n_clusters: int,
        eps: float = 0.5,
        n_layers: int = 4,
        use_delivery: bool = True,
        use_gcn: bool = True,
        nu: float = 1.0,
        hidden_dims: tuple[int, ...] = (500, 500, 2000, 10),
    ) -> None:
        super().__init__()
        if not 1 <= n_layers <= len(hidden_dims):
            raise ValueError(f"n_layers must be in 1..{len(hidden_dims)}")
        self.eps = eps
        self.n_layers = n_layers
        self.use_delivery = use_delivery
        self.use_gcn = use_gcn
        self.nu = nu
        self.ae = AutoEncoder(input_dim, hidden_dims)
        self.mu = nn.Parameter(torch.empty(n_clusters, hidden_dims[-1]))
        nn.init.xavier_normal_(self.mu)
        dims = [input_dim, *hidden_dims[-n_layers:], n_clusters]
        self.gcn = nn.ModuleList(GCNLayer(i, o) for i, o in zip(dims, dims[1:]))

    def soft_assignment(self, h: Tensor) -> Tensor:
        """Student t similarity between latent codes and centres (paper Eq. 11).

        Args:
            h: Latent representations H^(L) of shape (N, d_L).

        Returns:
            Q of shape (N, K) with rows summing to one.
        """
        dist = (h.unsqueeze(1) - self.mu).pow(2).sum(2)
        q = (1 + dist / self.nu).pow(-(self.nu + 1) / 2)
        return q / q.sum(1, keepdim=True)

    def forward(self, x: Tensor, adj: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Run the autoencoder and the GCN on the whole graph.

        Args:
            x: Features of shape (N, d).
            adj: Normalised sparse adjacency D^-1/2 (A + I) D^-1/2.

        Returns:
            X_hat (N, d), Q (N, K) and Z (N, K).
        """
        x_hat, hidden = self.ae(x)
        adj = adj if self.use_gcn else None
        eps = self.eps if self.use_delivery else 0.0
        z = self.gcn[0](x, adj).relu()
        delivered = hidden[-self.n_layers :]
        for i, (layer, h) in enumerate(zip(self.gcn[1:], delivered)):
            z = layer((1 - eps) * z + eps * h, adj)
            if i < self.n_layers - 1:
                z = z.relu()
        return x_hat, self.soft_assignment(hidden[-1]), z.softmax(1)
