"""Model components for the SDCN project.

Implement the model from the paper and project experiments in this module.
Do not copy the authors' original source code.
Notation and pseudo-code: docs/pseudocode.md.
"""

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
