"""Self-check for the SDCN model and its training loop.

Run from the repository root: ``python -m tests.test_sdcn``
"""

import torch

from src.model import SDCN, GCNLayer
from src.train import pretrain_ae, target_distribution, train_sdcn


def identity(n: int) -> torch.Tensor:
    return torch.eye(n).to_sparse()


def test_gcn_layer_is_adj_x_w() -> None:
    adj = torch.tensor([[0.5, 0.5], [0.0, 1.0]])
    layer = GCNLayer(3, 4)
    x = torch.randn(2, 3)
    assert torch.allclose(layer(x, adj.to_sparse()), adj @ x @ layer.weight)


def test_soft_assignment_matches_eq11() -> None:
    model = SDCN(input_dim=8, n_clusters=2)
    with torch.no_grad():
        model.mu.zero_()
        model.mu[1, 0] = 3.0
    # h = 0: kernels 1 and 1 / (1 + 9) with nu = 1
    q = model.soft_assignment(torch.zeros(1, 10))
    assert torch.allclose(q, torch.tensor([[10 / 11, 1 / 11]]))


def test_target_distribution_matches_eq12() -> None:
    q = torch.tensor([[0.8, 0.2], [0.4, 0.6]])
    # f = [1.2, 0.8]; q^2 / f = [[8/15, 0.05], [2/15, 0.45]], then row-normalised
    expected = torch.tensor([[32 / 35, 3 / 35], [8 / 35, 27 / 35]])
    assert torch.allclose(target_distribution(q), expected)


def test_forward_shapes_and_layer_variants() -> None:
    x = torch.randn(6, 8)
    for n_layers, dims in [
        (4, [8, 500, 500, 2000, 10, 3]),
        (2, [8, 2000, 10, 3]),
        (1, [8, 10, 3]),
    ]:
        model = SDCN(input_dim=8, n_clusters=3, n_layers=n_layers)
        assert [layer.weight.shape[0] for layer in model.gcn] == dims[:-1]
        assert model.gcn[-1].weight.shape[1] == 3
        x_hat, q, z = model(x, identity(6))
        assert x_hat.shape == x.shape and q.shape == z.shape == (6, 3)
        assert torch.allclose(q.sum(1), torch.ones(6))
        assert torch.allclose(z.sum(1), torch.ones(6))


def test_variant_switches() -> None:
    torch.manual_seed(0)
    x = torch.randn(6, 8)
    ring = (torch.eye(6) + torch.eye(6).roll(1, 0)) / 2
    model = SDCN(input_dim=8, n_clusters=3)
    z = model(x, ring.to_sparse())[2]
    model.use_gcn = False  # SDCN-MLP: the graph must be ignored
    assert torch.allclose(model(x, ring.to_sparse())[2], model(x, identity(6))[2])
    assert not torch.allclose(model(x, ring.to_sparse())[2], z)
    model.use_gcn, model.use_delivery = True, False  # SDCN-w/o equals eps = 0
    without = model(x, ring.to_sparse())[2]
    model.use_delivery, model.eps = True, 0.0
    assert torch.allclose(model(x, ring.to_sparse())[2], without)


def test_train_separates_blobs() -> None:
    torch.manual_seed(0)
    y = torch.arange(3).repeat_interleave(100)
    x = torch.randn(3, 16)[y] * 3 + torch.randn(300, 16) * 0.3
    same = (y[:, None] == y[None, :]).float()  # ideal graph, self-loops included
    adj = (same / 100).to_sparse()
    model = SDCN(input_dim=16, n_clusters=3)
    pretrain_ae(model.ae, x)  # required by Algorithm 1; Z stays mixed without it
    result = train_sdcn(model, x, adj, epochs=30)
    assert len(result["history"]) == 30
    for key in ("pred_z", "pred_q"):
        pred = torch.as_tensor(result[key])
        # one predicted label per true cluster, all three different
        assert all(len(pred[y == c].unique()) == 1 for c in range(3)), key
        assert len(pred.unique()) == 3, key


if __name__ == "__main__":
    test_gcn_layer_is_adj_x_w()
    test_soft_assignment_matches_eq11()
    test_target_distribution_matches_eq12()
    test_forward_shapes_and_layer_variants()
    test_variant_switches()
    test_train_separates_blobs()
    print("OK")
