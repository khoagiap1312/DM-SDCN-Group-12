"""Baseline clustering methods for comparison with SDCN (Bo et al., WWW 2020).

Implements the baselines from Section 4.2 of the paper from scratch:
    - K-means (on raw features, ``n_init=20``)
    - AE + K-means (using the shared pretrained ``AutoEncoder`` from ``src.model``)
    - DEC (Xie et al., ICML 2016)
    - IDEC (Guo et al., IJCAI 2017)
    - GAE (Kipf & Welling, 2016; optional graph baseline, ``d-256-16``)

All DNN-based baselines accept a ``pretrained_ae`` instance (cloned internally
so the caller's checkpoint is never mutated) to ensure fair comparison with SDCN.
"""

from __future__ import annotations

import copy
from typing import Any, Sequence

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch import Tensor, nn

from .data import normalize_adj, sparse_mx_to_torch_sparse_tensor
from .metrics import aggregate_metrics, evaluate_clustering
from .model import AutoEncoder, reconstruction_loss
from .train import pretrain_ae
from .utils import get_device, set_seed


def student_t_distribution(
    z: Tensor, centroids: Tensor, v: float = 1.0
) -> Tensor:
    """Compute soft cluster assignments Q via Student's t-distribution (Eq. 11).

    Args:
        z: Latent representations of shape ``(N, d_latent)``.
        centroids: Cluster center matrix of shape ``(K, d_latent)``.
        v: Degrees of freedom of Student's t-distribution (paper: ``v = 1.0``).

    Returns:
        Row-normalized soft assignment matrix ``Q`` of shape ``(N, K)``.
    """
    sq_dist = ((z.unsqueeze(1) - centroids.unsqueeze(0)) ** 2).sum(dim=2)
    q = (1.0 + sq_dist / v).pow(-(v + 1.0) / 2.0)
    return q / q.sum(dim=1, keepdim=True).clamp_min(1e-12)


def target_distribution(q: Tensor) -> Tensor:
    """Compute sharpened auxiliary target distribution P from Q (Eq. 12).

    Args:
        q: Soft assignment distribution of shape ``(N, K)``.

    Returns:
        Detached row-normalized target distribution ``P`` of shape ``(N, K)``.
    """
    q_det = q.detach()
    freq = q_det.sum(dim=0, keepdim=True).clamp_min(1e-12)
    weight = (q_det ** 2) / freq
    return weight / weight.sum(dim=1, keepdim=True).clamp_min(1e-12)


def kl_divergence(p: Tensor, q: Tensor) -> Tensor:
    """Compute mean sample-wise KL divergence ``KL(P || Q)`` (Eq. 13).

    Args:
        p: Target distribution of shape ``(N, K)``.
        q: Predicted distribution of shape ``(N, K)``.

    Returns:
        Scalar mean KL divergence ``(1/N) * sum_{i,j} p_ij log(p_ij / q_ij)``.
    """
    return F.kl_div(torch.log(q.clamp_min(1e-12)), p, reduction="batchmean")


def _infer_n_clusters(
    y: np.ndarray | None, n_clusters: int | None
) -> int:
    """Resolve the number of clusters K from explicit argument or labels."""
    if n_clusters is not None:
        return int(n_clusters)
    if y is None:
        raise ValueError("Either n_clusters or y must be provided.")
    return int(len(np.unique(y)))


def _prepare_autoencoder(
    x: np.ndarray,
    pretrained_ae: AutoEncoder | None,
    pretrain_epochs: int,
    pretrain_lr: float,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> tuple[AutoEncoder, list[float]]:
    """Clone an existing pretrained AE or pretrain a fresh one via ``pretrain_ae``."""
    if pretrained_ae is not None:
        ae = copy.deepcopy(pretrained_ae).to(device)
        ae.eval()
        return ae, []

    set_seed(seed)
    ae = AutoEncoder(input_dim=x.shape[1])
    history = pretrain_ae(
        ae,
        x,
        epochs=pretrain_epochs,
        lr=pretrain_lr,
        batch_size=batch_size,
        device=str(device),
    )
    return ae, history


@torch.no_grad()
def extract_ae_embeddings(
    ae: AutoEncoder,
    x: np.ndarray | Tensor,
    batch_size: int = 1024,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Extract final encoder embeddings ``H^(L)`` from an ``AutoEncoder``.

    Args:
        ae: Trained ``AutoEncoder`` module.
        x: Feature matrix of shape ``(N, d)``.
        batch_size: Inference batch size.
        device: Torch compute device.

    Returns:
        NumPy ``float32`` array of latent representations of shape ``(N, d_L)``.
    """
    dev = get_device(device)
    ae.to(dev).eval()
    x_tensor = torch.as_tensor(x, dtype=torch.float32)
    chunks: list[np.ndarray] = []
    for start in range(0, len(x_tensor), batch_size):
        batch = x_tensor[start : start + batch_size].to(dev)
        _, hidden = ae(batch)
        chunks.append(hidden[-1].cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


def run_kmeans(
    x: np.ndarray,
    y: np.ndarray | None = None,
    n_clusters: int | None = None,
    n_init: int = 20,
    seed: int = 0,
) -> dict[str, Any]:
    """Run K-means directly on raw data features (paper: ``n_init=20``).

    Args:
        x: Feature matrix of shape ``(N, d)``.
        y: Optional ground-truth labels of shape ``(N,)`` for evaluation.
        n_clusters: Number of clusters K. Inferred from ``y`` if omitted.
        n_init: Number of K-means random restarts (paper: 20).
        seed: Random seed for K-means initialization.

    Returns:
        Dictionary containing ``y_pred``, ``metrics`` (if ``y`` is given),
        ``centroids``, and ``inertia``.
    """
    k = _infer_n_clusters(y, n_clusters)
    x_arr = np.asarray(x, dtype=np.float32)
    km = KMeans(n_clusters=k, n_init=n_init, random_state=seed)
    y_pred = km.fit_predict(x_arr).astype(np.int64)
    metrics = evaluate_clustering(y, y_pred) if y is not None else None
    return {
        "y_pred": y_pred,
        "metrics": metrics,
        "centroids": km.cluster_centers_.astype(np.float32),
        "inertia": float(km.inertia_),
    }


def run_ae_kmeans(
    x: np.ndarray,
    y: np.ndarray | None = None,
    n_clusters: int | None = None,
    pretrained_ae: AutoEncoder | None = None,
    pretrain_epochs: int = 30,
    pretrain_lr: float = 1e-3,
    batch_size: int = 256,
    n_init: int = 20,
    seed: int = 0,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Run two-stage AE + K-means on pretrained autoencoder embeddings.

    Args:
        x: Feature matrix of shape ``(N, d)``.
        y: Optional ground-truth labels of shape ``(N,)`` for evaluation.
        n_clusters: Number of clusters K. Inferred from ``y`` if omitted.
        pretrained_ae: Optional pretrained ``AutoEncoder``. If omitted, a new
            model is pretrained via ``src.train.pretrain_ae``.
        pretrain_epochs: Autoencoder pretraining epochs (paper: 30).
        pretrain_lr: Autoencoder pretraining learning rate (paper: 1e-3).
        batch_size: Mini-batch size for pretraining (paper: 256).
        n_init: Number of K-means initializations (paper: 20).
        seed: Random seed for reproducibility.
        device: Torch device (defaults to CUDA if available).

    Returns:
        Dictionary with ``y_pred``, ``metrics``, ``embeddings``, ``centroids``,
        and ``pretrain_history``.
    """
    k = _infer_n_clusters(y, n_clusters)
    dev = get_device(device)
    x_arr = np.asarray(x, dtype=np.float32)

    ae, pretrain_history = _prepare_autoencoder(
        x=x_arr,
        pretrained_ae=pretrained_ae,
        pretrain_epochs=pretrain_epochs,
        pretrain_lr=pretrain_lr,
        batch_size=batch_size,
        seed=seed,
        device=dev,
    )
    embeddings = extract_ae_embeddings(ae, x_arr, device=dev)
    km = KMeans(n_clusters=k, n_init=n_init, random_state=seed)
    y_pred = km.fit_predict(embeddings).astype(np.int64)
    metrics = evaluate_clustering(y, y_pred) if y is not None else None
    return {
        "y_pred": y_pred,
        "metrics": metrics,
        "embeddings": embeddings,
        "centroids": km.cluster_centers_.astype(np.float32),
        "pretrain_history": pretrain_history,
    }


class DeepEmbeddedClustering(nn.Module):
    """Shared neural module for DEC and IDEC built on ``AutoEncoder``.

    Args:
        autoencoder: Pretrained ``AutoEncoder`` instance.
        n_clusters: Number of clusters K.
        v: Student's t-distribution degrees of freedom (default: 1.0).
    """

    def __init__(
        self,
        autoencoder: AutoEncoder,
        n_clusters: int,
        v: float = 1.0,
    ) -> None:
        super().__init__()
        self.ae = autoencoder
        latent_dim = autoencoder.encoder[-1].out_features
        self.cluster_centers = nn.Parameter(torch.zeros(n_clusters, latent_dim))
        self.v = v

    def encode(self, x: Tensor) -> Tensor:
        """Run only the encoder layers to obtain the latent embedding ``H^(L)``."""
        h = x
        for i, layer in enumerate(self.ae.encoder):
            h = layer(h)
            if i < len(self.ae.encoder) - 1:
                h = h.relu()
        return h

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Compute reconstruction, latent embedding, and soft assignment Q.

        Args:
            x: Input batch of shape ``(B, d)``.

        Returns:
            Tuple ``(x_hat, z, q)`` where ``x_hat`` has shape ``(B, d)``,
            ``z`` has shape ``(B, d_L)``, and ``q`` has shape ``(B, K)``.
        """
        x_hat, hidden = self.ae(x)
        z = hidden[-1]
        q = student_t_distribution(z, self.cluster_centers, v=self.v)
        return x_hat, z, q


def _train_dec_or_idec(
    x: np.ndarray,
    y: np.ndarray | None,
    n_clusters: int | None,
    use_reconstruction: bool,
    gamma: float,
    update_interval: int,
    epochs: int,
    lr: float,
    batch_size: int,
    tol: float,
    v: float,
    recon_loss_mode: str,
    pretrained_ae: AutoEncoder | None,
    pretrain_epochs: int,
    pretrain_lr: float,
    n_init: int,
    seed: int,
    device: str | torch.device | None,
    wandb_run: Any | None,
) -> dict[str, Any]:
    """Shared training loop for DEC (``use_reconstruction=False``) and IDEC."""
    if update_interval < 1:
        raise ValueError(f"update_interval must be >= 1, got {update_interval}")
    if recon_loss_mode not in {"mse", "paper"}:
        raise ValueError(
            f"recon_loss_mode must be 'mse' or 'paper', got '{recon_loss_mode}'"
        )

    k = _infer_n_clusters(y, n_clusters)
    dev = get_device(device)
    x_arr = np.asarray(x, dtype=np.float32)

    ae, pretrain_history = _prepare_autoencoder(
        x=x_arr,
        pretrained_ae=pretrained_ae,
        pretrain_epochs=pretrain_epochs,
        pretrain_lr=pretrain_lr,
        batch_size=batch_size,
        seed=seed,
        device=dev,
    )

    set_seed(seed)
    init_z = extract_ae_embeddings(ae, x_arr, device=dev)
    km = KMeans(n_clusters=k, n_init=n_init, random_state=seed)
    y_pred_last = km.fit_predict(init_z).astype(np.int64)

    model = DeepEmbeddedClustering(ae, n_clusters=k, v=v).to(dev)
    with torch.no_grad():
        model.cluster_centers.copy_(
            torch.as_tensor(km.cluster_centers_, dtype=torch.float32, device=dev)
        )

    if use_reconstruction:
        params: list[nn.Parameter] = list(model.parameters())
    else:
        params = list(model.ae.encoder.parameters()) + [model.cluster_centers]

    optimizer = torch.optim.Adam(params, lr=lr)
    x_tensor = torch.as_tensor(x_arr, dtype=torch.float32, device=dev)
    n_samples = len(x_tensor)

    history: list[dict[str, float]] = []
    p_full: Tensor | None = None

    for epoch in range(epochs):
        if epoch % update_interval == 0:
            model.eval()
            with torch.no_grad():
                z_all = model.encode(x_tensor)
                q_all = student_t_distribution(
                    z_all, model.cluster_centers, v=v
                )
                p_full = target_distribution(q_all)
                y_pred_cur = q_all.argmax(dim=1).cpu().numpy().astype(np.int64)

            delta_label = float(np.mean(y_pred_cur != y_pred_last))
            y_pred_last = y_pred_cur
            if epoch > 0 and tol > 0.0 and delta_label < tol:
                break
        else:
            delta_label = float("nan")

        assert p_full is not None
        model.train()
        total_loss = 0.0
        total_clu = 0.0
        total_res = 0.0

        perm = torch.randperm(n_samples, device=dev)
        for batch_idx in perm.split(batch_size):
            batch_x = x_tensor[batch_idx]
            batch_p = p_full[batch_idx]

            if use_reconstruction:
                x_hat, _, batch_q = model(batch_x)
                loss_clu = kl_divergence(batch_p, batch_q)
                if recon_loss_mode == "mse":
                    loss_res = F.mse_loss(x_hat, batch_x)
                else:
                    loss_res = reconstruction_loss(batch_x, x_hat)
                loss = loss_res + gamma * loss_clu
            else:
                batch_z = model.encode(batch_x)
                batch_q = student_t_distribution(
                    batch_z, model.cluster_centers, v=v
                )
                loss_clu = kl_divergence(batch_p, batch_q)
                loss_res = torch.zeros((), device=dev)
                loss = loss_clu

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            bs = len(batch_idx)
            total_loss += loss.item() * bs
            total_clu += loss_clu.item() * bs
            total_res += loss_res.item() * bs

        entry = {
            "epoch": float(epoch + 1),
            "loss_total": total_loss / n_samples,
            "loss_clu": total_clu / n_samples,
            "loss_res": total_res / n_samples,
        }
        if not np.isnan(delta_label):
            entry["delta_label"] = delta_label
        history.append(entry)

        if wandb_run is not None:
            wandb_run.log(entry)

    model.eval()
    with torch.no_grad():
        z_final = model.encode(x_tensor)
        q_final = student_t_distribution(z_final, model.cluster_centers, v=v)
        y_pred = q_final.argmax(dim=1).cpu().numpy().astype(np.int64)

    metrics = evaluate_clustering(y, y_pred) if y is not None else None
    return {
        "y_pred": y_pred,
        "metrics": metrics,
        "q": q_final.cpu().numpy().astype(np.float32),
        "embeddings": z_final.cpu().numpy().astype(np.float32),
        "history": history,
        "pretrain_history": pretrain_history,
        "epochs_run": len(history),
    }


def run_dec(
    x: np.ndarray,
    y: np.ndarray | None = None,
    n_clusters: int | None = None,
    update_interval: int = 1,
    epochs: int = 200,
    lr: float = 1e-3,
    batch_size: int = 256,
    tol: float = 1e-3,
    v: float = 1.0,
    pretrained_ae: AutoEncoder | None = None,
    pretrain_epochs: int = 30,
    pretrain_lr: float = 1e-3,
    n_init: int = 20,
    seed: int = 0,
    device: str | torch.device | None = None,
    wandb_run: Any | None = None,
) -> dict[str, Any]:
    """Run Deep Embedded Clustering (DEC; Xie et al., ICML 2016).

    Optimizes encoder weights and cluster centroids via ``KL(P || Q)`` without
    a reconstruction loss term. Per Bo et al. (Section 4.2), tune
    ``update_interval`` in ``{1, 3, 5}``.

    Args:
        x: Feature matrix of shape ``(N, d)``.
        y: Optional ground-truth labels of shape ``(N,)`` for evaluation.
        n_clusters: Number of clusters K. Inferred from ``y`` if omitted.
        update_interval: Number of epochs between target distribution P updates.
        epochs: Maximum fine-tuning epochs.
        lr: Adam learning rate.
        batch_size: Mini-batch size (paper: 256).
        tol: Early-stopping threshold on fraction of changed assignments.
            Set to ``0.0`` to run all ``epochs``.
        v: Student's t degrees of freedom (default: 1.0).
        pretrained_ae: Optional pretrained ``AutoEncoder`` (cloned internally).
        pretrain_epochs: Pretraining epochs if ``pretrained_ae`` is None.
        pretrain_lr: Pretraining learning rate if ``pretrained_ae`` is None.
        n_init: K-means restarts for centroid initialization (paper: 20).
        seed: Random seed.
        device: Torch compute device.
        wandb_run: Optional active W&B run object for per-epoch logging.

    Returns:
        Dictionary containing ``y_pred``, ``metrics``, ``q``, ``embeddings``,
        ``history``, ``pretrain_history``, and ``epochs_run``.
    """
    return _train_dec_or_idec(
        x=x,
        y=y,
        n_clusters=n_clusters,
        use_reconstruction=False,
        gamma=1.0,
        update_interval=update_interval,
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        tol=tol,
        v=v,
        recon_loss_mode="mse",
        pretrained_ae=pretrained_ae,
        pretrain_epochs=pretrain_epochs,
        pretrain_lr=pretrain_lr,
        n_init=n_init,
        seed=seed,
        device=device,
        wandb_run=wandb_run,
    )


def run_idec(
    x: np.ndarray,
    y: np.ndarray | None = None,
    n_clusters: int | None = None,
    gamma: float = 0.1,
    update_interval: int = 1,
    epochs: int = 200,
    lr: float = 1e-3,
    batch_size: int = 256,
    tol: float = 1e-3,
    v: float = 1.0,
    recon_loss_mode: str = "mse",
    pretrained_ae: AutoEncoder | None = None,
    pretrain_epochs: int = 30,
    pretrain_lr: float = 1e-3,
    n_init: int = 20,
    seed: int = 0,
    device: str | torch.device | None = None,
    wandb_run: Any | None = None,
) -> dict[str, Any]:
    """Run Improved Deep Embedded Clustering (IDEC; Guo et al., IJCAI 2017).

    Jointly optimizes the full autoencoder and cluster centroids with
    ``L = L_res + gamma * KL(P || Q)``. Per Bo et al. (Section 4.2), tune
    ``update_interval`` in ``{1, 3, 5}`` and ``gamma`` in
    ``{1, 0.1, 0.01, 0.001}``.

    Args:
        x: Feature matrix of shape ``(N, d)``.
        y: Optional ground-truth labels of shape ``(N,)`` for evaluation.
        n_clusters: Number of clusters K. Inferred from ``y`` if omitted.
        gamma: Weight on the clustering KL loss term.
        update_interval: Number of epochs between target distribution P updates.
        epochs: Maximum fine-tuning epochs.
        lr: Adam learning rate.
        batch_size: Mini-batch size (paper: 256).
        tol: Early-stopping threshold on fraction of changed assignments.
        v: Student's t degrees of freedom (default: 1.0).
        recon_loss_mode: ``"mse"`` for mean squared error (default, matches
            standard PyTorch IDEC scaling with ``gamma in [1e-3, 1]``) or
            ``"paper"`` for ``src.model.reconstruction_loss`` (Eq. 5).
        pretrained_ae: Optional pretrained ``AutoEncoder`` (cloned internally).
        pretrain_epochs: Pretraining epochs if ``pretrained_ae`` is None.
        pretrain_lr: Pretraining learning rate if ``pretrained_ae`` is None.
        n_init: K-means restarts for centroid initialization (paper: 20).
        seed: Random seed.
        device: Torch compute device.
        wandb_run: Optional active W&B run object for per-epoch logging.

    Returns:
        Dictionary containing ``y_pred``, ``metrics``, ``q``, ``embeddings``,
        ``history``, ``pretrain_history``, and ``epochs_run``.
    """
    return _train_dec_or_idec(
        x=x,
        y=y,
        n_clusters=n_clusters,
        use_reconstruction=True,
        gamma=gamma,
        update_interval=update_interval,
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        tol=tol,
        v=v,
        recon_loss_mode=recon_loss_mode,
        pretrained_ae=pretrained_ae,
        pretrain_epochs=pretrain_epochs,
        pretrain_lr=pretrain_lr,
        n_init=n_init,
        seed=seed,
        device=device,
        wandb_run=wandb_run,
    )


class GAEModel(nn.Module):
    """Two-layer Graph Autoencoder (Kipf & Welling, 2016) with ``d-256-16`` encoder.

    Args:
        input_dim: Input node feature dimension ``d``.
        hidden_dim: Hidden GCN layer width (paper: 256).
        latent_dim: Embedding dimension (paper: 16).
    """

    def __init__(
        self, input_dim: int, hidden_dim: int = 256, latent_dim: int = 16
    ) -> None:
        super().__init__()
        self.w1 = nn.Linear(input_dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, latent_dim, bias=False)
        nn.init.xavier_uniform_(self.w1.weight)
        nn.init.xavier_uniform_(self.w2.weight)

    def forward(self, x: Tensor, adj_norm: Tensor) -> Tensor:
        """Encode node features using two sparse graph convolutions.

        Args:
            x: Node feature matrix of shape ``(N, d)``.
            adj_norm: Normalized sparse adjacency tensor of shape ``(N, N)``.

        Returns:
            Node embeddings ``Z`` of shape ``(N, latent_dim)``.
        """
        h = F.relu(torch.sparse.mm(adj_norm, self.w1(x)))
        return torch.sparse.mm(adj_norm, self.w2(h))


def run_gae(
    x: np.ndarray,
    adj_raw: sp.spmatrix,
    y: np.ndarray | None = None,
    n_clusters: int | None = None,
    hidden_dim: int = 256,
    latent_dim: int = 16,
    epochs: int = 30,
    lr: float = 1e-3,
    n_init: int = 20,
    l2_normalize_embeddings: bool = True,
    seed: int = 0,
    exact_max_nodes: int = 5000,
    device: str | torch.device | None = None,
    wandb_run: Any | None = None,
) -> dict[str, Any]:
    """Run Graph Autoencoder (GAE) + K-means baseline (paper: ``d-256-16``, 30 epochs).

    Uses exact pos-weighted binary cross-entropy on the adjacency matrix when
    ``N <= exact_max_nodes``, and balanced edge-sampled BCE on larger graphs
    so memory remains bounded on both CPU and Colab T4 GPUs.

    Args:
        x: Feature matrix of shape ``(N, d)``.
        adj_raw: Raw (unnormalized) symmetric sparse adjacency matrix ``A``
            of shape ``(N, N)``.
        y: Optional ground-truth labels of shape ``(N,)`` for evaluation.
        n_clusters: Number of clusters K. Inferred from ``y`` if omitted.
        hidden_dim: First GCN layer dimension (paper: 256).
        latent_dim: Output embedding dimension (paper: 16).
        epochs: Training epochs (paper: 30).
        lr: Adam learning rate (default: ``1e-3``).
        n_init: K-means restarts (paper: 20).
        l2_normalize_embeddings: If True, L2-normalize node embeddings before
            K-means so clustering reflects angular similarity rather than node
            degree magnitude.
        seed: Random seed.
        exact_max_nodes: Threshold below which full ``N x N`` BCE is computed.
        device: Torch compute device.
        wandb_run: Optional active W&B run for per-epoch loss logging.

    Returns:
        Dictionary with ``y_pred``, ``metrics``, ``embeddings``, and ``history``.
    """
    k = _infer_n_clusters(y, n_clusters)
    dev = get_device(device)
    set_seed(seed)

    x_tensor = torch.as_tensor(x, dtype=torch.float32, device=dev)
    n_nodes = x_tensor.shape[0]

    adj_csr = sp.csr_matrix(adj_raw, dtype=np.float32)
    adj_csr.data[:] = 1.0
    adj_norm = sparse_mx_to_torch_sparse_tensor(
        normalize_adj(adj_csr, add_self_loops=True), device=dev
    )
    adj_label_sp = (
        adj_csr + sp.eye(n_nodes, dtype=np.float32, format="csr")
    ).tocoo()
    adj_label_sp.data[:] = 1.0

    model = GAEModel(
        input_dim=x_tensor.shape[1],
        hidden_dim=hidden_dim,
        latent_dim=latent_dim,
    ).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    use_exact = n_nodes <= exact_max_nodes
    if use_exact:
        adj_target = torch.from_numpy(adj_label_sp.toarray()).to(dev)
        n_pos = float(adj_target.sum().item())
        n_total = float(n_nodes * n_nodes)
        pos_weight = torch.tensor(
            [(n_total - n_pos) / max(n_pos, 1.0)], dtype=torch.float32, device=dev
        )
        norm_factor = n_total / max(2.0 * (n_total - n_pos), 1.0)
    else:
        pos_row = torch.from_numpy(adj_label_sp.row.astype(np.int64)).to(dev)
        pos_col = torch.from_numpy(adj_label_sp.col.astype(np.int64)).to(dev)
        n_pos_edges = len(pos_row)

    history: list[dict[str, float]] = []
    for epoch in range(epochs):
        model.train()
        z = model(x_tensor, adj_norm)

        if use_exact:
            logits = z @ z.T
            loss = norm_factor * F.binary_cross_entropy_with_logits(
                logits, adj_target, pos_weight=pos_weight
            )
        else:
            pos_logits = (z[pos_row] * z[pos_col]).sum(dim=1)
            neg_row = torch.randint(0, n_nodes, (n_pos_edges,), device=dev)
            neg_col = torch.randint(0, n_nodes, (n_pos_edges,), device=dev)
            neg_logits = (z[neg_row] * z[neg_col]).sum(dim=1)
            logits = torch.cat([pos_logits, neg_logits], dim=0)
            targets = torch.cat(
                [
                    torch.ones(n_pos_edges, device=dev),
                    torch.zeros(n_pos_edges, device=dev),
                ],
                dim=0,
            )
            loss = F.binary_cross_entropy_with_logits(logits, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        entry = {"epoch": float(epoch + 1), "loss_gae": float(loss.item())}
        history.append(entry)
        if wandb_run is not None:
            wandb_run.log(entry)

    model.eval()
    with torch.no_grad():
        embeddings = model(x_tensor, adj_norm).cpu().numpy().astype(np.float32)

    km_input = embeddings
    if l2_normalize_embeddings:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        km_input = embeddings / np.maximum(norms, 1e-12)

    km = KMeans(n_clusters=k, n_init=n_init, random_state=seed)
    y_pred = km.fit_predict(km_input).astype(np.int64)
    metrics = evaluate_clustering(y, y_pred) if y is not None else None
    return {
        "y_pred": y_pred,
        "metrics": metrics,
        "embeddings": embeddings,
        "history": history,
    }


def grid_search_dec(
    x: np.ndarray,
    y: np.ndarray,
    update_intervals: Sequence[int] = (1, 3, 5),
    select_metric: str = "acc",
    pretrained_ae: AutoEncoder | None = None,
    seed: int = 0,
    **kwargs: Any,
) -> dict[str, Any]:
    """Search ``update_interval`` for DEC as specified in Bo et al. Section 4.2.

    Args:
        x: Feature matrix of shape ``(N, d)``.
        y: Ground-truth labels of shape ``(N,)``.
        update_intervals: Candidate update intervals (paper: ``(1, 3, 5)``).
        select_metric: Metric key used to pick the best configuration.
        pretrained_ae: Optional shared pretrained ``AutoEncoder``.
        seed: Random seed.
        **kwargs: Additional keyword arguments forwarded to :func:`run_dec`.

    Returns:
        Dictionary with ``best_params``, ``best_result``, and ``trials``.
    """
    trials: list[dict[str, Any]] = []
    best_score = -float("inf")
    best_params: dict[str, Any] = {}
    best_result: dict[str, Any] = {}

    for interval in update_intervals:
        res = run_dec(
            x=x,
            y=y,
            update_interval=interval,
            pretrained_ae=pretrained_ae,
            seed=seed,
            **kwargs,
        )
        assert res["metrics"] is not None
        score = res["metrics"][select_metric]
        trials.append({"update_interval": interval, "metrics": res["metrics"]})
        if score > best_score:
            best_score = score
            best_params = {"update_interval": interval}
            best_result = res

    return {
        "best_params": best_params,
        "best_result": best_result,
        "trials": trials,
    }


def grid_search_idec(
    x: np.ndarray,
    y: np.ndarray,
    update_intervals: Sequence[int] = (1, 3, 5),
    gammas: Sequence[float] = (1.0, 0.1, 0.01, 0.001),
    select_metric: str = "acc",
    pretrained_ae: AutoEncoder | None = None,
    seed: int = 0,
    **kwargs: Any,
) -> dict[str, Any]:
    """Search ``(update_interval, gamma)`` for IDEC per Bo et al. Section 4.2.

    Args:
        x: Feature matrix of shape ``(N, d)``.
        y: Ground-truth labels of shape ``(N,)``.
        update_intervals: Candidate update intervals (paper: ``(1, 3, 5)``).
        gammas: Candidate clustering loss weights (paper: ``(1, 0.1, 0.01, 0.001)``).
        select_metric: Metric key used to pick the best configuration.
        pretrained_ae: Optional shared pretrained ``AutoEncoder``.
        seed: Random seed.
        **kwargs: Additional keyword arguments forwarded to :func:`run_idec`.

    Returns:
        Dictionary with ``best_params``, ``best_result``, and ``trials``.
    """
    trials: list[dict[str, Any]] = []
    best_score = -float("inf")
    best_params: dict[str, Any] = {}
    best_result: dict[str, Any] = {}

    for interval in update_intervals:
        for gamma in gammas:
            res = run_idec(
                x=x,
                y=y,
                gamma=gamma,
                update_interval=interval,
                pretrained_ae=pretrained_ae,
                seed=seed,
                **kwargs,
            )
            assert res["metrics"] is not None
            score = res["metrics"][select_metric]
            trials.append(
                {
                    "update_interval": interval,
                    "gamma": gamma,
                    "metrics": res["metrics"],
                }
            )
            if score > best_score:
                best_score = score
                best_params = {"update_interval": interval, "gamma": gamma}
                best_result = res

    return {
        "best_params": best_params,
        "best_result": best_result,
        "trials": trials,
    }


def run_baseline_seeds(
    method: str,
    x: np.ndarray,
    y: np.ndarray,
    seeds: Sequence[int] = tuple(range(10)),
    adj_raw: sp.spmatrix | None = None,
    pretrained_aes: dict[int, AutoEncoder] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run a baseline across multiple random seeds and aggregate ``mean ± std``.

    Args:
        method: One of ``{"kmeans", "ae", "dec", "idec", "gae"}``.
        x: Feature matrix of shape ``(N, d)``.
        y: Ground-truth labels of shape ``(N,)``.
        seeds: Sequence of random seeds (paper: 10 runs).
        adj_raw: Raw sparse adjacency matrix (required only for ``"gae"``).
        pretrained_aes: Optional mapping ``seed -> pretrained AutoEncoder`` to
            reuse shared pretrained checkpoints across ``ae``, ``dec``, ``idec``.
        **kwargs: Additional keyword arguments forwarded to the baseline runner.

    Returns:
        Dictionary with ``"summary"`` (output of :func:`aggregate_metrics`)
        and ``"runs"`` (list of per-seed metric dictionaries).
    """
    key = method.strip().lower()
    per_seed_metrics: list[dict[str, float]] = []

    for seed in seeds:
        ae = pretrained_aes.get(seed) if pretrained_aes is not None else None
        if key == "kmeans":
            res = run_kmeans(x=x, y=y, seed=seed, **kwargs)
        elif key == "ae":
            res = run_ae_kmeans(x=x, y=y, pretrained_ae=ae, seed=seed, **kwargs)
        elif key == "dec":
            res = run_dec(x=x, y=y, pretrained_ae=ae, seed=seed, **kwargs)
        elif key == "idec":
            res = run_idec(x=x, y=y, pretrained_ae=ae, seed=seed, **kwargs)
        elif key == "gae":
            if adj_raw is None:
                raise ValueError("adj_raw is required when method='gae'.")
            res = run_gae(x=x, adj_raw=adj_raw, y=y, seed=seed, **kwargs)
        else:
            raise ValueError(
                f"Unknown baseline '{method}'. Expected: kmeans, ae, dec, idec, gae."
            )
        assert res["metrics"] is not None
        per_seed_metrics.append(res["metrics"])

    return {
        "summary": aggregate_metrics(per_seed_metrics),
        "runs": per_seed_metrics,
    }
