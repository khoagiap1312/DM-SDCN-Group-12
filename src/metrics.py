"""Evaluation metrics for clustering experiments (ACC, NMI, ARI, macro-F1).

Implements the four clustering metrics reported in Bo et al. (WWW 2020):
    - Accuracy (ACC) after optimal one-to-one cluster-to-class alignment via
      the Hungarian algorithm.
    - Normalized Mutual Information (NMI).
    - Adjusted Rand Index (ARI).
    - Macro-averaged F1-score (F1) computed on the Hungarian-aligned labels.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
)


def _validate_label_arrays(
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and convert label sequences to matching 1D ``int64`` arrays."""
    true_arr = np.asarray(y_true, dtype=np.int64).ravel()
    pred_arr = np.asarray(y_pred, dtype=np.int64).ravel()
    if true_arr.size == 0 or pred_arr.size == 0:
        raise ValueError("Label arrays must be non-empty.")
    if true_arr.shape != pred_arr.shape:
        raise ValueError(
            f"Shape mismatch: y_true has {true_arr.shape}, y_pred has {pred_arr.shape}"
        )
    return true_arr, pred_arr


def align_cluster_labels(
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
) -> tuple[np.ndarray, dict[int, int]]:
    """Align predicted cluster IDs to ground-truth class labels via Hungarian matching.

    Builds the contingency matrix between unique true classes and unique
    predicted clusters, then solves the maximum-weight bipartite matching
    problem using ``scipy.optimize.linear_sum_assignment``. Any unmatched extra
    predicted clusters (when ``n_pred > n_true``) are mapped to distinct
    out-of-range sentinel labels so they are counted as misclassifications.

    Args:
        y_true: Ground-truth class labels of shape ``(N,)``.
        y_pred: Predicted cluster assignments of shape ``(N,)``.

    Returns:
        Tuple ``(y_aligned, mapping)`` where:
            - ``y_aligned`` is an ``int64`` array of shape ``(N,)`` with
              predicted cluster IDs remapped into the true label space.
            - ``mapping`` is a dictionary mapping each predicted cluster ID to
              its assigned label.
    """
    true_arr, pred_arr = _validate_label_arrays(y_true, y_pred)

    true_classes, true_inv = np.unique(true_arr, return_inverse=True)
    pred_clusters, pred_inv = np.unique(pred_arr, return_inverse=True)

    contingency = np.zeros((len(true_classes), len(pred_clusters)), dtype=np.int64)
    np.add.at(contingency, (true_inv, pred_inv), 1)

    row_ind, col_ind = linear_sum_assignment(-contingency)

    mapping: dict[int, int] = {}
    for r, c in zip(row_ind, col_ind):
        mapping[int(pred_clusters[c])] = int(true_classes[r])

    next_unmatched = int(true_classes.max()) + 1
    for cluster_id in pred_clusters:
        cid = int(cluster_id)
        if cid not in mapping:
            mapping[cid] = next_unmatched
            next_unmatched += 1

    lookup = np.array(
        [mapping[int(cid)] for cid in pred_clusters], dtype=np.int64
    )
    y_aligned = lookup[pred_inv]
    return y_aligned, mapping


def clustering_accuracy(
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
) -> float:
    """Compute clustering accuracy (ACC) after Hungarian label alignment.

    Args:
        y_true: Ground-truth class labels of shape ``(N,)``.
        y_pred: Predicted cluster assignments of shape ``(N,)``.

    Returns:
        Clustering accuracy in ``[0.0, 1.0]``.
    """
    true_arr, pred_arr = _validate_label_arrays(y_true, y_pred)
    y_aligned, _ = align_cluster_labels(true_arr, pred_arr)
    return float(np.mean(y_aligned == true_arr))


def clustering_nmi(
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
) -> float:
    """Compute Normalized Mutual Information (NMI) with arithmetic mean normalization.

    Args:
        y_true: Ground-truth class labels of shape ``(N,)``.
        y_pred: Predicted cluster assignments of shape ``(N,)``.

    Returns:
        NMI score in ``[0.0, 1.0]``.
    """
    true_arr, pred_arr = _validate_label_arrays(y_true, y_pred)
    return float(
        normalized_mutual_info_score(
            true_arr, pred_arr, average_method="arithmetic"
        )
    )


def clustering_ari(
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
) -> float:
    """Compute Adjusted Rand Index (ARI).

    Args:
        y_true: Ground-truth class labels of shape ``(N,)``.
        y_pred: Predicted cluster assignments of shape ``(N,)``.

    Returns:
        ARI score in ``[-1.0, 1.0]`` (``1.0`` indicates perfect clustering).
    """
    true_arr, pred_arr = _validate_label_arrays(y_true, y_pred)
    return float(adjusted_rand_score(true_arr, pred_arr))


def clustering_macro_f1(
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
) -> float:
    """Compute macro-averaged F1-score after Hungarian label alignment.

    Averages F1 across all ground-truth classes (so collapsed/missing clusters
    receive F1 = 0.0 instead of being omitted).

    Args:
        y_true: Ground-truth class labels of shape ``(N,)``.
        y_pred: Predicted cluster assignments of shape ``(N,)``.

    Returns:
        Macro F1-score in ``[0.0, 1.0]``.
    """
    true_arr, pred_arr = _validate_label_arrays(y_true, y_pred)
    y_aligned, _ = align_cluster_labels(true_arr, pred_arr)
    true_labels = np.unique(true_arr)
    return float(
        f1_score(
            true_arr,
            y_aligned,
            labels=true_labels,
            average="macro",
            zero_division=0,
        )
    )


def evaluate_clustering(
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
) -> dict[str, float]:
    """Compute all four clustering metrics in one pass (ACC, NMI, ARI, macro-F1).

    Args:
        y_true: Ground-truth class labels of shape ``(N,)``.
        y_pred: Predicted cluster assignments of shape ``(N,)``.

    Returns:
        Dictionary with keys ``"acc"``, ``"nmi"``, ``"ari"``, and ``"f1"``,
        each as a Python float in ``[0, 1]`` (``[-1, 1]`` for ARI).
    """
    true_arr, pred_arr = _validate_label_arrays(y_true, y_pred)
    y_aligned, _ = align_cluster_labels(true_arr, pred_arr)
    true_labels = np.unique(true_arr)

    acc = float(np.mean(y_aligned == true_arr))
    nmi = float(
        normalized_mutual_info_score(
            true_arr, pred_arr, average_method="arithmetic"
        )
    )
    ari = float(adjusted_rand_score(true_arr, pred_arr))
    f1 = float(
        f1_score(
            true_arr,
            y_aligned,
            labels=true_labels,
            average="macro",
            zero_division=0,
        )
    )
    return {"acc": acc, "nmi": nmi, "ari": ari, "f1": f1}


def aggregate_metrics(
    runs: Sequence[dict[str, float]],
    ddof: int = 0,
) -> dict[str, dict[str, float]]:
    """Aggregate clustering metrics across multiple runs into mean and std.

    Args:
        runs: Sequence of metric dictionaries returned by
            :func:`evaluate_clustering`.
        ddof: Delta degrees of freedom passed to ``numpy.std`` (default: 0).

    Returns:
        Dictionary mapping each metric key to ``{"mean": float, "std": float}``.

    Raises:
        ValueError: If ``runs`` is empty.
    """
    if not runs:
        raise ValueError("Cannot aggregate an empty sequence of runs.")
    keys = ("acc", "nmi", "ari", "f1")
    summary: dict[str, dict[str, float]] = {}
    for key in keys:
        values = np.array([run[key] for run in runs], dtype=np.float64)
        summary[key] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=ddof)),
        }
    return summary


def format_metrics(
    summary: dict[str, dict[str, float]],
    scale: float = 100.0,
    decimals: int = 2,
) -> dict[str, str]:
    """Format aggregated ``mean ± std`` metrics as Table 2 style strings.

    Args:
        summary: Output of :func:`aggregate_metrics`.
        scale: Multiplicative display factor (default: ``100.0`` for percentages).
        decimals: Number of decimal digits (default: ``2``).

    Returns:
        Dictionary mapping metric keys to formatted strings like ``"78.08±0.19"``.
    """
    return {
        key: f"{stats['mean'] * scale:.{decimals}f}±{stats['std'] * scale:.{decimals}f}"
        for key, stats in summary.items()
    }
