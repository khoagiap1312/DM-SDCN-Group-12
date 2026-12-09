"""Self-checks for dataset loading, KNN graphs, normalization, and Stage 1 milestone.

Run from the repository root: ``python -m tests.test_data``
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from src.data import (
    drop_edges,
    knn_graph,
    load_dataset,
    normalize_adj,
    sparse_mx_to_torch_sparse_tensor,
)
from src.model import AutoEncoder
from src.train import pretrain_ae
from src.utils import set_seed, sha256_file, verify_sha256

EXPECTED_STATS: dict[str, tuple[int, int, int]] = {
    "usps": (9298, 256, 10),
    "hhar": (10299, 561, 6),
    "reut": (10000, 2000, 4),
    "acm": (3025, 1870, 3),
    "dblp": (4057, 334, 4),
    "cite": (3327, 3703, 6),
}


def test_utils_seed_and_sha256() -> None:
    set_seed(123)
    a_np = np.random.randn(5)
    a_th = torch.randn(5)
    set_seed(123)
    assert np.allclose(a_np, np.random.randn(5))
    assert torch.allclose(a_th, torch.randn(5))

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "sample.bin"
        p.write_bytes(b"sdcn-group-12")
        digest = sha256_file(p)
        verify_sha256(p, digest)
        try:
            verify_sha256(p, "0" * 64)
            raise AssertionError("Expected ValueError on SHA-256 mismatch")
        except ValueError:
            pass


def test_knn_graph_methods_and_mutual() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 8)).astype(np.float32)

    for method in ("heat", "dot", "cosine"):
        adj_union = knn_graph(x, k=4, method=method, mutual=False)
        adj_mutual = knn_graph(x, k=4, method=method, mutual=True)

        assert sp.issparse(adj_union) and adj_union.shape == (40, 40)
        assert adj_union.diagonal().sum() == 0
        assert (adj_union - adj_union.T).nnz == 0
        assert adj_mutual.diagonal().sum() == 0
        assert (adj_mutual - adj_mutual.T).nnz == 0
        # Mutual KNN edges are always a subset of union KNN edges.
        assert adj_mutual.nnz <= adj_union.nnz
        assert (adj_mutual - adj_union.minimum(adj_mutual)).nnz == 0

    adj_w = knn_graph(x, k=3, method="heat", t=2.0, weighted=True)
    assert adj_w.data.min() > 0.0 and adj_w.data.max() <= 1.0 + 1e-6


def test_drop_edges_and_normalize_adj() -> None:
    # 5-node graph with node 4 completely isolated.
    rows = [0, 1, 1, 2, 2, 3]
    cols = [1, 0, 2, 1, 3, 2]
    adj = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(5, 5)
    )

    dropped = drop_edges(adj, drop_rate=0.5, seed=7)
    assert (dropped - dropped.T).nnz == 0
    assert dropped.diagonal().sum() == 0
    assert dropped.nnz <= adj.nnz

    norm = normalize_adj(adj, add_self_loops=True)
    dense_a_tilde = adj.toarray() + np.eye(5, dtype=np.float32)
    deg = dense_a_tilde.sum(axis=1)
    d_inv_sqrt = np.diag(np.power(deg, -0.5))
    expected = d_inv_sqrt @ dense_a_tilde @ d_inv_sqrt
    assert np.allclose(norm.toarray(), expected, atol=1e-6)
    assert np.isfinite(norm.data).all()
    # Isolated node 4 gets 1.0 on diagonal after adding self-loop.
    assert np.isclose(norm[4, 4], 1.0)

    t_adj = sparse_mx_to_torch_sparse_tensor(norm)
    assert t_adj.is_sparse and t_adj.shape == (5, 5)
    feat = torch.ones((5, 3), dtype=torch.float32)
    out = torch.sparse.mm(t_adj, feat)
    assert out.shape == (5, 3) and torch.isfinite(out).all()


def test_load_all_six_datasets_and_pretrain_integration() -> None:
    for name, (exp_n, exp_d, exp_k) in EXPECTED_STATS.items():
        x, y, adj = load_dataset(name, data_dir="data", download=False)
        assert x.shape == (exp_n, exp_d), (name, x.shape)
        assert x.dtype == np.float32
        assert np.isfinite(x).all(), f"Non-finite values in {name}"
        assert y.shape == (exp_n,) and y.dtype == np.int64
        assert np.array_equal(np.unique(y), np.arange(exp_k)), (name, np.unique(y))
        assert sp.issparse(adj) and adj.shape == (exp_n, exp_n)
        assert np.isfinite(adj.data).all()
        assert abs(adj - adj.T).max() < 1e-5, f"{name} adjacency is not symmetric"
        assert (adj.diagonal() > 0).all(), f"{name} missing self-loops"
        print(
            f"  [OK] {name:4s}: X={x.shape}, K={exp_k}, "
            f"adj_nnz={adj.nnz:,}, sym_err={abs(adj - adj.T).max():.1e}"
        )

    # Alias and torch sparse tensor check.
    x_reut, y_reut, t_adj = load_dataset(
        "Reuters", data_dir="data", download=False, return_torch_adj=True
    )
    assert x_reut.shape == (10000, 2000) and len(y_reut) == 10000
    assert t_adj.is_sparse and t_adj.shape == (10000, 10000)

    # Stage 1 milestone: verify load_dataset feeds directly into NKhoa's pretrain_ae.
    set_seed(0)
    x_acm, _, adj_acm = load_dataset(
        "ACM", data_dir="data", download=False, return_torch_adj=True
    )
    ae = AutoEncoder(input_dim=x_acm.shape[1])
    history = pretrain_ae(ae, x_acm, epochs=3, lr=1e-3, batch_size=256)
    assert len(history) == 3 and history[-1] < history[0], history
    # Check sparse multiplication compatibility for Stage 2 GCNLayer.
    out = torch.sparse.mm(adj_acm, torch.from_numpy(x_acm))
    assert out.shape == x_acm.shape and torch.isfinite(out).all()
    print(f"  [OK] ACM pretrain_ae (3 epochs): {history[0]:.4f} -> {history[-1]:.4f}")


if __name__ == "__main__":
    test_utils_seed_and_sha256()
    test_knn_graph_methods_and_mutual()
    test_drop_edges_and_normalize_adj()
    test_load_all_six_datasets_and_pretrain_integration()
    print("ALL STAGE 1 DATA TESTS PASSED")
