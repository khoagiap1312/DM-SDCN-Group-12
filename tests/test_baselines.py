"""Self-checks for baseline clustering implementations (K-means, AE, DEC, IDEC, GAE).

Run from the repository root: ``python -m tests.test_baselines``
"""

from __future__ import annotations

import numpy as np
import torch

from src.baselines import (
    grid_search_dec,
    grid_search_idec,
    kl_divergence,
    run_ae_kmeans,
    run_baseline_seeds,
    run_dec,
    run_gae,
    run_idec,
    run_kmeans,
    student_t_distribution,
    target_distribution,
)
from src.data import knn_graph
from src.model import AutoEncoder
from src.train import pretrain_ae
from src.utils import set_seed


def _make_blobs(n_per_cluster: int = 80, dim: int = 32, seed: int = 0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=4.0, size=(3, dim))
    xs, ys = [], []
    for c in range(3):
        xs.append(centers[c] + rng.normal(scale=0.5, size=(n_per_cluster, dim)))
        ys.append(np.full(n_per_cluster, c, dtype=np.int64))
    x = np.vstack(xs).astype(np.float32)
    y = np.concatenate(ys)
    return x, y


def test_distributions_and_kl_formula() -> None:
    torch.manual_seed(0)
    z = torch.randn(16, 10)
    mu = torch.randn(4, 10)

    q = student_t_distribution(z, mu, v=1.0)
    assert q.shape == (16, 4)
    assert torch.allclose(q.sum(dim=1), torch.ones(16), atol=1e-6)
    assert (q > 0).all()

    p = target_distribution(q)
    assert p.shape == (16, 4) and not p.requires_grad
    assert torch.allclose(p.sum(dim=1), torch.ones(16), atol=1e-6)

    assert torch.isclose(kl_divergence(p, p), torch.tensor(0.0), atol=1e-6)
    manual_kl = (p * torch.log(p.clamp_min(1e-12) / q.clamp_min(1e-12))).sum() / len(p)
    assert torch.isclose(kl_divergence(p, q), manual_kl, atol=1e-5)


def test_all_baselines_and_no_ae_mutation() -> None:
    x, y = _make_blobs(n_per_cluster=80, dim=32, seed=0)

    # K-means
    res_km = run_kmeans(x, y, seed=0)
    assert res_km["metrics"]["acc"] > 0.95, res_km["metrics"]

    # Shared pretrained AE
    set_seed(0)
    shared_ae = AutoEncoder(input_dim=x.shape[1])
    pretrain_ae(shared_ae, x, epochs=10, lr=1e-3, batch_size=64, device="cpu")
    orig_weights = [p.detach().clone() for p in shared_ae.parameters()]

    # AE + K-means
    res_ae = run_ae_kmeans(x, y, pretrained_ae=shared_ae, seed=0, device="cpu")
    assert res_ae["metrics"]["acc"] > 0.95, res_ae["metrics"]

    # DEC
    res_dec = run_dec(
        x, y, update_interval=1, epochs=15, lr=1e-3, batch_size=64,
        pretrained_ae=shared_ae, seed=0, device="cpu",
    )
    assert res_dec["metrics"]["acc"] > 0.95, res_dec["metrics"]

    # IDEC
    res_idec = run_idec(
        x, y, gamma=0.1, update_interval=1, epochs=15, lr=1e-3, batch_size=64,
        pretrained_ae=shared_ae, seed=0, device="cpu",
    )
    assert res_idec["metrics"]["acc"] > 0.95, res_idec["metrics"]

    # Verify shared pretrained_ae was NOT mutated by DEC/IDEC.
    for w_before, p_after in zip(orig_weights, shared_ae.parameters()):
        assert torch.equal(w_before, p_after.detach().cpu())

    # GAE
    adj_raw = knn_graph(x, k=5, method="heat")
    res_gae = run_gae(
        x, adj_raw=adj_raw, y=y, epochs=30, seed=0, device="cpu"
    )
    assert res_gae["metrics"]["acc"] > 0.90, res_gae["metrics"]

    # Grid search & multi-seed runner smoke checks
    gs_dec = grid_search_dec(
        x, y, update_intervals=(1, 3), epochs=5, batch_size=64,
        pretrained_ae=shared_ae, seed=0, device="cpu",
    )
    assert len(gs_dec["trials"]) == 2
    gs_idec = grid_search_idec(
        x, y, update_intervals=(1,), gammas=(0.1, 0.01), epochs=5, batch_size=64,
        pretrained_ae=shared_ae, seed=0, device="cpu",
    )
    assert len(gs_idec["trials"]) == 2

    multi = run_baseline_seeds("kmeans", x, y, seeds=(0, 1))
    assert len(multi["runs"]) == 2 and multi["summary"]["acc"]["mean"] > 0.95


if __name__ == "__main__":
    test_distributions_and_kl_formula()
    test_all_baselines_and_no_ae_mutation()
    print("ALL BASELINE TESTS PASSED")
