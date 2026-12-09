"""Dataset loading, KNN graph construction, and sparse adjacency normalization.

Implements data utilities for the six benchmark datasets in Bo et al. (WWW 2020),
including automatic download from the group's public Hugging Face mirror,
SHA-256 integrity checks, KNN graph construction (heat kernel, dot-product,
cosine, mutual KNN), random edge dropout, and symmetric sparse normalization.
"""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch

from .utils import verify_sha256

HF_DATASET_REPO = "gikey1312/sdcn-datasets"
HF_ARCHIVE_FILENAME = "sdcn_datasets.zip"
HF_ARCHIVE_SHA256 = (
    "452c32f9b9e72f0ceeca86f6b60a16a6b7a5c17f67e76335c281636ad47130bf"
)

FILE_SHA256: dict[str, str] = {
    "acm.txt": "d17f923ab9ba3cd3e835441075095603bafd5db2b5a1171c0d8a81e4de265659",
    "acm_graph.txt": "54529a64f7b2cd373b3cee450afec900bcf34de3dfb87fe436552efe48b15c87",
    "acm_label.txt": "a1637c25de4e946d027f131cc02a2f8cae268ac8488fc12fa22e9b275603ead3",
    "cite.txt": "63f67dcf8ee7879507c4469208c4e5cd63e52f2920b0f7809dcee2f325471d8d",
    "cite_graph.txt": "29da9311f1b3060f564263ca6f15e98af459b45f13bee0a6979beb4c41ba6494",
    "cite_label.txt": "877820efe71f99632dffc43a74503ec84e26ad08c1f6df8bc7ae0ed7554c6cd5",
    "dblp.txt": "db75502016b31ecf792b4361c106f3513284ec2f8ee66c3ce68fbd0c9ec839ee",
    "dblp_graph.txt": "cadb495a8810b48866ee9a2c92b2b10a7137406476c94eb4ebee642f268df984",
    "dblp_label.txt": "31c369e801d7c6891b2d7b31d4c1f2718d69aca498d23a8c48945061fcdc0da6",
    "hhar.txt": "1f44a43b170b74cdee097ea75b1d6bd98fd9b7663b0d4dad44eee37b38874a25",
    "hhar_label.txt": "5a88e22e6aa7fc975dedf551eb32cf394f3181ebaa921567f85e6b09b8a8df67",
    "reut.txt": "d3fa345c92e9b4798a25edfd764acfe9a13b9e6da8dfb06ffa5e99c477f3c488",
    "reut_label.txt": "389bb6aecf89a54552336b3b6fe41477fd16ce06848761d173f8b691a6a92874",
    "usps.txt": "83c2fdd51886bf23ac4861e33204b3ba5e2363f57c4109b39febbbf64c45212a",
    "usps_label.txt": "40e1e201b590cff58953314463591499f72831426073a77483fee648b9c98e91",
}

DATASET_ALIASES: dict[str, str] = {
    "usps": "usps",
    "hhar": "hhar",
    "reut": "reut",
    "reuters": "reut",
    "acm": "acm",
    "dblp": "dblp",
    "cite": "cite",
    "citeseer": "cite",
}

DATASET_SPECS: dict[str, dict[str, Any]] = {
    "usps": {
        "has_graph": False,
        "n_clusters": 10,
        "default_method": "heat",
        "default_k": 3,
        "default_epochs": 200,
        "default_lr": 1e-3,
    },
    "hhar": {
        "has_graph": False,
        "n_clusters": 6,
        "default_method": "heat",
        "default_k": 3,
        "default_epochs": 200,
        "default_lr": 1e-3,
    },
    "reut": {
        "has_graph": False,
        "n_clusters": 4,
        "default_method": "dot",
        "default_k": 3,
        "default_epochs": 200,
        "default_lr": 1e-4,
    },
    "acm": {
        "has_graph": True,
        "n_clusters": 3,
        "default_method": None,
        "default_k": None,
        "default_epochs": 50,
        "default_lr": 1e-3,
    },
    "dblp": {
        "has_graph": True,
        "n_clusters": 4,
        "default_method": None,
        "default_k": None,
        "default_epochs": 50,
        "default_lr": 1e-3,
    },
    "cite": {
        "has_graph": True,
        "n_clusters": 6,
        "default_method": None,
        "default_k": None,
        "default_epochs": 50,
        "default_lr": 1e-4,
    },
}


def canonical_dataset_name(name: str) -> str:
    """Resolve a dataset name or alias to its canonical short key.

    Args:
        name: Dataset name (case-insensitive), e.g., ``"usps"``, ``"Reuters"``,
            or ``"Citeseer"``.

    Returns:
        Canonical short key in ``{"usps", "hhar", "reut", "acm", "dblp", "cite"}``.

    Raises:
        ValueError: If ``name`` is not a supported benchmark dataset.
    """
    key = name.strip().lower()
    if key not in DATASET_ALIASES:
        supported = ", ".join(sorted(DATASET_SPECS))
        raise ValueError(f"Unknown dataset '{name}'. Supported: {supported}")
    return DATASET_ALIASES[key]


def _required_files(canonical: str) -> list[str]:
    files = [f"{canonical}.txt", f"{canonical}_label.txt"]
    if DATASET_SPECS[canonical]["has_graph"]:
        files.append(f"{canonical}_graph.txt")
    return files


def download_datasets(
    data_dir: str | Path = "data",
    repo_id: str = HF_DATASET_REPO,
    filename: str = HF_ARCHIVE_FILENAME,
    expected_sha256: str | None = HF_ARCHIVE_SHA256,
) -> Path:
    """Download and extract the clean SDCN benchmark archive from Hugging Face.

    Uses ``huggingface_hub`` when available and falls back to direct HTTPS
    download from Hugging Face Datasets otherwise.

    Args:
        data_dir: Root directory where ``raw/`` will be populated.
        repo_id: Public Hugging Face dataset repository ID.
        filename: Zip archive filename inside the dataset repository.
        expected_sha256: Expected SHA-256 digest of the downloaded archive.
            Pass ``None`` to skip archive checksum verification.

    Returns:
        Path to the extracted ``raw/`` directory containing the 15 ``.txt`` files.
    """
    root = Path(data_dir)
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive_path = root / filename

    if not archive_path.exists():
        try:
            from huggingface_hub import hf_hub_download

            downloaded = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    repo_type="dataset",
                )
            )
            shutil.copyfile(downloaded, archive_path)
        except ImportError:
            url = (
                f"https://huggingface.co/datasets/{repo_id}/resolve/main/{filename}"
            )
            urllib.request.urlretrieve(url, archive_path)

    if expected_sha256 is not None:
        verify_sha256(archive_path, expected_sha256)

    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            member_name = Path(info.filename).name
            if not member_name.endswith(".txt"):
                continue
            (raw_dir / member_name).write_bytes(zf.read(info))

    return raw_dir


def _resolve_raw_dir(
    canonical: str, data_dir: str | Path, download: bool
) -> Path:
    """Locate the directory holding raw ``.txt`` files, downloading if needed."""
    base = Path(data_dir)
    needed = _required_files(canonical)

    for candidate in (base, base / "raw"):
        if all((candidate / fname).exists() for fname in needed):
            return candidate

    if not download:
        raise FileNotFoundError(
            f"Missing raw files for '{canonical}' under {base}. "
            "Pass download=True or run download_datasets()."
        )

    raw_dir = download_datasets(base)
    if not all((raw_dir / fname).exists() for fname in needed):
        raise FileNotFoundError(
            f"Archive extracted to {raw_dir}, but required files {needed} are missing."
        )
    return raw_dir


def knn_graph(
    x: np.ndarray,
    k: int,
    method: str = "heat",
    t: float = 2.0,
    mutual: bool = False,
    weighted: bool = False,
    chunk_size: int = 1024,
) -> sp.csr_matrix:
    """Construct an undirected K-nearest neighbor graph from raw features.

    Implements Section 3.1 of Bo et al. (WWW 2020) for ``heat`` (Eq. 1) and
    ``dot`` (Eq. 2), plus ``cosine`` similarity and mutual-KNN symmetrization
    for the graph ablation study.

    Args:
        x: Feature matrix of shape ``(N, d)``.
        k: Number of nearest neighbors per node (``1 <= k < N``).
        method: Similarity metric in ``{"heat", "dot", "cosine"}``.
            ``"heat"`` uses squared Euclidean distance (monotone equivalent to
            ``exp(-||x_i - x_j||^2 / t)`` for top-k selection, avoiding underflow).
            ``"dot"`` uses inner product ``x_j^T x_i``.
            ``"cosine"`` uses L2-normalized inner product.
        t: Heat kernel temperature parameter (> 0), used when ``method="heat"``
            and ``weighted=True``.
        mutual: If True, keep an undirected edge ``(i, j)`` only when ``j`` is in
            ``i``'s top-k and ``i`` is in ``j``'s top-k (mutual KNN). Otherwise
            take the undirected union of directed top-k edges.
        weighted: If True, weight edges by the similarity value; if False,
            return an unweighted binary (0/1) adjacency matrix.
        chunk_size: Number of rows processed per block to bound peak memory.

    Returns:
        Symmetric ``scipy.sparse.csr_matrix`` of shape ``(N, N)`` with zero
        diagonal and ``float32`` dtype.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix, got shape {x_arr.shape}")
    n_samples = x_arr.shape[0]
    if not (1 <= k < n_samples):
        raise ValueError(f"k must satisfy 1 <= k < N ({n_samples}), got {k}")

    metric = method.strip().lower()
    if metric not in {"heat", "dot", "cosine"}:
        raise ValueError(
            f"Unknown method '{method}'. Expected one of: 'heat', 'dot', 'cosine'"
        )
    if metric == "heat" and t <= 0:
        raise ValueError(f"Heat kernel parameter t must be positive, got {t}")

    if metric == "cosine":
        norms = np.linalg.norm(x_arr, axis=1, keepdims=True)
        x_work = x_arr / np.maximum(norms, 1e-12)
        sq_norms = None
    elif metric == "heat":
        x_work = x_arr
        sq_norms = np.einsum("ij,ij->i", x_work, x_work)
    else:
        x_work = x_arr
        sq_norms = None

    rows = np.empty(n_samples * k, dtype=np.int64)
    cols = np.empty(n_samples * k, dtype=np.int64)
    vals = np.ones(n_samples * k, dtype=np.float32)

    for start in range(0, n_samples, chunk_size):
        end = min(start + chunk_size, n_samples)
        block = x_work[start:end]
        gram = block @ x_work.T

        if metric == "heat":
            assert sq_norms is not None
            dist_sq = sq_norms[start:end, None] + sq_norms[None, :] - 2.0 * gram
            np.maximum(dist_sq, 0.0, out=dist_sq)
            sim = -dist_sq
        else:
            sim = gram

        # Exclude self-connections before selecting top-k neighbors.
        local_idx = np.arange(end - start)
        sim[local_idx, start + local_idx] = -np.inf

        topk = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
        topk_scores = np.take_along_axis(sim, topk, axis=1)
        # Deterministic ordering within each node's top-k list.
        order = np.argsort(-topk_scores, axis=1, kind="stable")
        topk = np.take_along_axis(topk, order, axis=1)

        slot_start = start * k
        slot_end = end * k
        rows[slot_start:slot_end] = np.repeat(np.arange(start, end), k)
        cols[slot_start:slot_end] = topk.ravel()

        if weighted:
            ordered_scores = np.take_along_axis(topk_scores, order, axis=1).ravel()
            if metric == "heat":
                vals[slot_start:slot_end] = np.exp(ordered_scores / t).astype(
                    np.float32
                )
            else:
                vals[slot_start:slot_end] = ordered_scores.astype(np.float32)

    directed = sp.csr_matrix(
        (vals, (rows, cols)), shape=(n_samples, n_samples), dtype=np.float32
    )
    if mutual:
        adj = directed.minimum(directed.T)
    else:
        adj = directed.maximum(directed.T)

    adj = adj.tolil()
    adj.setdiag(0.0)
    adj = adj.tocsr()
    adj.eliminate_zeros()
    return adj.astype(np.float32)


def drop_edges(
    adj: sp.spmatrix, drop_rate: float, seed: int = 42
) -> sp.csr_matrix:
    """Randomly drop a fraction of undirected edges from a symmetric adjacency matrix.

    Used for robustness ablation on graph structure. Operates on the strictly
    upper triangular entries and mirrors kept edges to preserve symmetry.

    Args:
        adj: Symmetric sparse adjacency matrix of shape ``(N, N)`` without
            self-loops (or any diagonal entries are removed).
        drop_rate: Fraction of undirected edges to drop in ``[0.0, 1.0)``.
        seed: Random seed for reproducible edge sampling.

    Returns:
        Symmetric ``scipy.sparse.csr_matrix`` with remaining edges and zero diagonal.
    """
    if not (0.0 <= drop_rate < 1.0):
        raise ValueError(f"drop_rate must be in [0.0, 1.0), got {drop_rate}")

    upper = sp.triu(adj, k=1).tocoo()
    if drop_rate == 0.0 or upper.nnz == 0:
        sym = upper + upper.T
        return sym.tocsr().astype(np.float32)

    rng = np.random.default_rng(seed)
    keep = rng.random(upper.nnz) >= drop_rate
    kept = sp.csr_matrix(
        (upper.data[keep], (upper.row[keep], upper.col[keep])),
        shape=adj.shape,
        dtype=np.float32,
    )
    sym = (kept + kept.T).tocsr()
    sym.eliminate_zeros()
    return sym.astype(np.float32)


def normalize_adj(
    adj: sp.spmatrix, add_self_loops: bool = True
) -> sp.csr_matrix:
    """Compute symmetric normalized adjacency ``D~^{-1/2} (A + I) D~^{-1/2}``.

    Implements Eq. 6 of Bo et al. (WWW 2020) in sparse matrix format, safely
    handling isolated nodes (zero-degree entries receive inverse-sqrt 0).

    Args:
        adj: Sparse adjacency matrix of shape ``(N, N)``.
        add_self_loops: If True, form ``A~ = A + I`` before normalization.

    Returns:
        Normalized ``scipy.sparse.csr_matrix`` of shape ``(N, N)`` with ``float32`` dtype.
    """
    adj_csr = sp.csr_matrix(adj, dtype=np.float32)
    if add_self_loops:
        adj_tilde = adj_csr + sp.eye(
            adj_csr.shape[0], dtype=np.float32, format="csr"
        )
    else:
        adj_tilde = adj_csr

    degrees = np.asarray(adj_tilde.sum(axis=1), dtype=np.float32).ravel()
    d_inv_sqrt = np.zeros_like(degrees, dtype=np.float32)
    positive = degrees > 0
    d_inv_sqrt[positive] = np.power(degrees[positive], -0.5)
    d_mat = sp.diags(d_inv_sqrt, format="csr")
    return (d_mat @ adj_tilde @ d_mat).tocsr().astype(np.float32)


def sparse_mx_to_torch_sparse_tensor(
    sparse_mx: sp.spmatrix,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Convert a SciPy sparse matrix to a coalesced PyTorch sparse COO tensor.

    Args:
        sparse_mx: SciPy sparse matrix of shape ``(N, M)``.
        device: Optional target device for the returned tensor.

    Returns:
        Coalesced ``torch.sparse_coo_tensor`` with ``torch.float32`` dtype.
    """
    coo = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((coo.row, coo.col)).astype(np.int64)
    )
    values = torch.from_numpy(coo.data)
    tensor = torch.sparse_coo_tensor(
        indices, values, size=coo.shape, dtype=torch.float32, device=device
    )
    return tensor.coalesce()


def _normalize_labels(y: np.ndarray) -> np.ndarray:
    """Remap arbitrary integer class labels to contiguous ``0..K-1``."""
    _, inverse = np.unique(y, return_inverse=True)
    return inverse.astype(np.int64)


def _edges_to_symmetric_adj(edges: np.ndarray, n_nodes: int) -> sp.csr_matrix:
    """Build an unweighted symmetric sparse adjacency matrix with zero diagonal."""
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError(f"Expected edge list of shape (E, 2), got {edges.shape}")
    u = edges[:, 0].astype(np.int64)
    v = edges[:, 1].astype(np.int64)
    if edges.size > 0 and (u.min() < 0 or v.min() < 0 or u.max() >= n_nodes or v.max() >= n_nodes):
        raise ValueError(f"Edge indices out of bounds for N={n_nodes}")

    mask = u != v
    u, v = u[mask], v[mask]
    ones = np.ones(len(u), dtype=np.float32)
    adj = sp.csr_matrix((ones, (u, v)), shape=(n_nodes, n_nodes), dtype=np.float32)
    adj = adj.maximum(adj.T).tocsr()
    adj.data[:] = 1.0
    adj.eliminate_zeros()
    return adj.astype(np.float32)


def _load_raw_arrays(
    canonical: str,
    raw_dir: Path,
    cache_dir: Path,
    verify_checksum: bool,
    use_cache: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Load (X, y, optional raw edges) with SHA-256 verification and ``.npz`` cache."""
    needed = _required_files(canonical)
    if verify_checksum:
        for fname in needed:
            verify_sha256(raw_dir / fname, FILE_SHA256[fname])

    cache_path = cache_dir / f"{canonical}.npz"
    if use_cache and cache_path.exists():
        with np.load(cache_path) as cached:
            x = cached["x"].astype(np.float32)
            y = cached["y"].astype(np.int64)
            edges = cached["edges"].astype(np.int64) if "edges" in cached else None
            return x, y, edges

    x = np.loadtxt(raw_dir / f"{canonical}.txt", dtype=np.float32)
    y_raw = np.loadtxt(raw_dir / f"{canonical}_label.txt", dtype=np.int64)
    y = _normalize_labels(y_raw)
    edges = (
        np.loadtxt(raw_dir / f"{canonical}_graph.txt", dtype=np.int64)
        if DATASET_SPECS[canonical]["has_graph"]
        else None
    )

    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        if edges is not None:
            np.savez_compressed(cache_path, x=x, y=y, edges=edges)
        else:
            np.savez_compressed(cache_path, x=x, y=y)

    return x, y, edges


def load_dataset(
    name: str,
    data_dir: str | Path = "data",
    k: int | None = None,
    method: str | None = None,
    mutual: bool = False,
    edge_drop_rate: float = 0.0,
    edge_drop_seed: int = 42,
    normalize: bool = True,
    return_torch_adj: bool = False,
    download: bool = True,
    verify_checksum: bool = True,
    use_cache: bool = True,
) -> tuple[np.ndarray, np.ndarray, sp.csr_matrix | torch.Tensor]:
    """Load one of the six SDCN benchmark datasets as ``(X, y, adj)``.

    Graph datasets (``acm``, ``dblp``, ``cite``) load their original undirected
    edges. Non-graph datasets (``usps``, ``hhar``, ``reut``) construct a KNN
    graph via :func:`knn_graph`. Labels are normalized to contiguous ``0..K-1``.

    Args:
        name: Dataset name or alias (``usps``, ``hhar``, ``reut``/``reuters``,
            ``acm``, ``dblp``, ``cite``/``citeseer``).
        data_dir: Root directory containing (or to download) dataset files.
        k: Number of neighbors for KNN graphs. Defaults to ``3`` for non-graph
            datasets; ignored for graph datasets.
        method: Similarity metric for KNN graphs (``"heat"``, ``"dot"``, or
            ``"cosine"``). Defaults to ``"heat"`` for USPS/HHAR and ``"dot"``
            for Reuters.
        mutual: If True, construct a mutual KNN graph for non-graph datasets.
        edge_drop_rate: Optional fraction of undirected edges to randomly drop
            before normalization (for graph robustness ablation).
        edge_drop_seed: Random seed used when ``edge_drop_rate > 0``.
        normalize: If True, return ``D~^{-1/2}(A + I)D~^{-1/2}`` via
            :func:`normalize_adj`; otherwise return the raw symmetric ``A``.
        return_torch_adj: If True, convert ``adj`` to a coalesced
            ``torch.sparse_coo_tensor``; otherwise return ``scipy.sparse.csr_matrix``.
        download: If True, automatically fetch missing files from Hugging Face.
        verify_checksum: If True, validate raw ``.txt`` files against SHA-256.
        use_cache: If True, cache parsed NumPy arrays in ``<data_dir>/cache/``.

    Returns:
        Tuple ``(X, y, adj)`` where:
            - ``X`` is a ``float32`` NumPy array of shape ``(N, d)``.
            - ``y`` is an ``int64`` NumPy array of shape ``(N,)`` in ``0..K-1``.
            - ``adj`` is a sparse ``(N, N)`` adjacency matrix (SciPy CSR or
              PyTorch sparse COO tensor).
    """
    canonical = canonical_dataset_name(name)
    spec = DATASET_SPECS[canonical]
    raw_dir = _resolve_raw_dir(canonical, data_dir=data_dir, download=download)
    cache_dir = Path(data_dir) / "cache"

    x, y, edges = _load_raw_arrays(
        canonical=canonical,
        raw_dir=raw_dir,
        cache_dir=cache_dir,
        verify_checksum=verify_checksum,
        use_cache=use_cache,
    )

    if spec["has_graph"]:
        assert edges is not None
        adj = _edges_to_symmetric_adj(edges, n_nodes=x.shape[0])
    else:
        k_use = spec["default_k"] if k is None else k
        method_use = spec["default_method"] if method is None else method
        adj = knn_graph(x, k=k_use, method=method_use, mutual=mutual)

    if edge_drop_rate > 0.0:
        adj = drop_edges(adj, drop_rate=edge_drop_rate, seed=edge_drop_seed)

    if normalize:
        adj = normalize_adj(adj, add_self_loops=True)

    if return_torch_adj:
        return x, y, sparse_mx_to_torch_sparse_tensor(adj)
    return x, y, adj
