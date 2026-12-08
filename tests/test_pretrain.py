"""Self-check for the autoencoder and its pretraining.

Run from the repository root: ``python -m tests.test_pretrain``
"""

import torch

from src.model import AutoEncoder, reconstruction_loss
from src.train import pretrain_ae


def test_shapes() -> None:
    x_hat, hidden = AutoEncoder(input_dim=32)(torch.randn(7, 32))
    assert x_hat.shape == (7, 32)
    assert [h.shape[1] for h in hidden] == [500, 500, 2000, 10]
    assert (hidden[-1] < 0).any(), "latent layer must be linear, not ReLU"


def test_loss_matches_paper_eq5() -> None:
    # ||X - X_hat||_F^2 / (2N) with N=2: (4 * 3^2) / 4 = 9
    assert reconstruction_loss(torch.zeros(2, 2), torch.full((2, 2), 3.0)) == 9


def test_pretrain_reduces_loss() -> None:
    torch.manual_seed(0)
    # Low-rank data in [0, 2], so a 10-dim bottleneck can reconstruct it.
    x = torch.sigmoid(torch.randn(600, 3) @ torch.randn(3, 32)) * 2
    model = AutoEncoder(input_dim=32)
    history = pretrain_ae(model, x.numpy(), epochs=5)
    assert len(history) == 5
    assert history[-1] < 0.5 * history[0], history
    assert not model.training


if __name__ == "__main__":
    test_shapes()
    test_loss_matches_paper_eq5()
    test_pretrain_reduces_loss()
    print("OK")
