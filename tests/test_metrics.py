"""Self-checks for clustering evaluation metrics (Hungarian ACC, NMI, ARI, F1).

Run from the repository root: ``python -m tests.test_metrics``
"""

from __future__ import annotations

import numpy as np

from src.metrics import (
    aggregate_metrics,
    align_cluster_labels,
    clustering_accuracy,
    clustering_ari,
    clustering_macro_f1,
    clustering_nmi,
    evaluate_clustering,
    format_metrics,
)


def test_perfect_permuted_clustering() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    y_pred = np.array([2, 2, 2, 0, 0, 0, 1, 1, 1])

    y_aligned, mapping = align_cluster_labels(y_true, y_pred)
    assert np.array_equal(y_aligned, y_true)
    assert mapping == {2: 0, 0: 1, 1: 2}

    metrics = evaluate_clustering(y_true, y_pred)
    for k in ("acc", "nmi", "ari", "f1"):
        assert np.isclose(metrics[k], 1.0), (k, metrics[k])

    assert np.isclose(clustering_accuracy(y_true, y_pred), 1.0)
    assert np.isclose(clustering_nmi(y_true, y_pred), 1.0)
    assert np.isclose(clustering_ari(y_true, y_pred), 1.0)
    assert np.isclose(clustering_macro_f1(y_true, y_pred), 1.0)


def test_collapsed_and_extra_clusters() -> None:
    # Collapsed: 3 true classes, only 2 predicted clusters (class 2 collapsed into 0).
    y_true = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    y_pred = np.array([5, 5, 5, 9, 9, 9, 5, 5, 5])
    metrics = evaluate_clustering(y_true, y_pred)
    assert np.isclose(metrics["acc"], 6 / 9)
    # Class 1: F1=1.0; one of {0,2} matched: precision=3/6, recall=3/3 -> F1=2/3;
    # unmatched true class gets F1=0.0 -> macro-F1 = (1 + 2/3 + 0) / 3 = 5/9.
    assert np.isclose(metrics["f1"], 5 / 9), metrics["f1"]

    # Extra predicted clusters (n_pred > n_true): extra cluster must NOT match a true class.
    y_true_2 = np.array([0, 0, 0, 1, 1, 1])
    y_pred_4 = np.array([0, 0, 2, 1, 1, 3])
    aligned, _ = align_cluster_labels(y_true_2, y_pred_4)
    assert np.isclose(np.mean(aligned == y_true_2), 4 / 6)


def test_consistency_and_aggregation() -> None:
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 5, size=200)
    y_pred = rng.integers(0, 5, size=200)

    ev = evaluate_clustering(y_true, y_pred)
    assert np.isclose(ev["acc"], clustering_accuracy(y_true, y_pred))
    assert np.isclose(ev["nmi"], clustering_nmi(y_true, y_pred))
    assert np.isclose(ev["ari"], clustering_ari(y_true, y_pred))
    assert np.isclose(ev["f1"], clustering_macro_f1(y_true, y_pred))

    runs = [
        {"acc": 0.78, "nmi": 0.79, "ari": 0.71, "f1": 0.77},
        {"acc": 0.80, "nmi": 0.81, "ari": 0.73, "f1": 0.79},
    ]
    agg = aggregate_metrics(runs)
    assert np.isclose(agg["acc"]["mean"], 0.79)
    assert np.isclose(agg["acc"]["std"], 0.01)
    formatted = format_metrics(agg)
    assert formatted["acc"] == "79.00±1.00", formatted


if __name__ == "__main__":
    test_perfect_permuted_clustering()
    test_collapsed_and_extra_clusters()
    test_consistency_and_aggregation()
    print("ALL METRIC TESTS PASSED")
