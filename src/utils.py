"""Shared utilities for reproducibility, checksums, W&B logging, and plotting."""

from __future__ import annotations

import hashlib
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch.

    Args:
        seed: Non-negative integer seed for reproducible runs.
        deterministic: If True, enable cuDNN deterministic mode and disable
            cuDNN benchmark auto-tuning on CUDA devices.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic and hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve the PyTorch compute device.

    Args:
        device: Explicit device string or ``torch.device``. Defaults to CUDA
            when available, otherwise CPU.

    Returns:
        Resolved ``torch.device`` instance.
    """
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute the hexadecimal SHA-256 digest of a file.

    Args:
        path: Path to the file to hash.
        chunk_size: Read buffer size in bytes (default: 1 MiB).

    Returns:
        Lowercase 64-character hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: str | Path, expected: str) -> None:
    """Verify that a file matches its expected SHA-256 checksum.

    Args:
        path: Path to the file to verify.
        expected: Expected hexadecimal SHA-256 digest (case-insensitive).

    Raises:
        ValueError: If the computed checksum does not match ``expected``.
    """
    actual = sha256_file(path)
    expected_norm = expected.strip().lower()
    if actual != expected_norm:
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {expected_norm}, got {actual}"
        )


def _resolve_secret(secret_name: str) -> str | None:
    """Look up an API key from environment variables or Google Colab Secrets."""
    value = os.environ.get(secret_name)
    if value:
        return value
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        return userdata.get(secret_name)
    except Exception:
        return None


DEFAULT_WANDB_ENTITY = "khoagiap1312-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm"
DEFAULT_WANDB_PROJECT = "dm-sdcn-group-12"


def init_wandb(
    project: str = DEFAULT_WANDB_PROJECT,
    name: str | None = None,
    config: dict[str, Any] | None = None,
    entity: str | None = DEFAULT_WANDB_ENTITY,
    tags: list[str] | None = None,
    group: str | None = None,
    mode: str | None = None,
    secret_name: str = "WANDB_API_KEY",
    **kwargs: Any,
) -> Any:
    """Initialize a Weights & Biases run with Colab-safe authentication.

    Reads ``secret_name`` from environment variables or Google Colab Secrets
    so credentials never need to be stored in notebooks or source files.

    Args:
        project: W&B project name.
        name: Optional display name for the run.
        config: Optional dictionary of hyperparameters/configuration.
        entity: Optional W&B team or username.
        tags: Optional list of run tags.
        group: Optional run group (e.g., dataset or experiment name).
        mode: Optional W&B mode (``"online"``, ``"offline"``, ``"disabled"``).
        secret_name: Environment variable / Colab Secret key holding the W&B API key.
        **kwargs: Additional keyword arguments forwarded to ``wandb.init``.

    Returns:
        Active ``wandb.sdk.wandb_run.Run`` object.
    """
    import wandb

    if mode != "disabled":
        api_key = _resolve_secret(secret_name)
        if api_key:
            wandb.login(key=api_key, relogin=False)

    return wandb.init(
        project=project,
        entity=entity,
        name=name,
        config=config,
        tags=tags,
        group=group,
        mode=mode,
        **kwargs,
    )


def save_figure(fig: Any, path: str | Path, dpi: int = 300) -> Path:
    """Save a matplotlib figure with tight layout and parent directory creation.

    Args:
        fig: Matplotlib ``Figure`` instance.
        path: Output image path (e.g., ``figures/ablation_graph.png``).
        dpi: Output resolution in dots per inch.

    Returns:
        Resolved ``Path`` to the saved image file.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    return out_path

def save_paper_table(
    df: Any,
    title: str,
    out_path: str | Path,
    figsize: tuple[float, float] = (13, 7.5),
    bold_row_max: bool = False,
    group_size: int | None = 4,
    metric_col_start: int = 2,
) -> Path:
    """Save a DataFrame as a publication-style booktabs table image.

    Args:
        df: Tabular ``pandas.DataFrame`` to render.
        title: Title displayed above the table.
        out_path: Output image path.
        figsize: Matplotlib figure size ``(width, height)`` in inches.
        bold_row_max: If True, bold the maximum numeric value in each row
            starting from column ``metric_col_start``.
        group_size: Draw a horizontal divider after every ``group_size`` data
            rows (e.g., 4 metrics per dataset). Pass ``None`` to disable.
        metric_col_start: First column index included when finding row maxima.

    Returns:
        Resolved ``Path`` to the saved image file.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")

    n_rows, n_cols = df.shape
    tbl = ax.table(cellText=df.values, colLabels=df.columns, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1.0, 1.45)

    # Find the column with the largest value in each row (when bold_row_max=True)
    row_best_col = {}
    if bold_row_max:
        for r in range(n_rows):
            best_c, best_v = None, -1e9
            for c in range(metric_col_start, n_cols):
                try:
                    v = float(str(df.iat[r, c]).split("±")[0])
                    if v > best_v:
                        best_v, best_c = v, c
                except ValueError:
                    pass
            if best_c is not None:
                row_best_col[r] = best_c

    for (r, c), cell in tbl.get_celld().items():
        cell.set_facecolor("white")
        cell.set_edgecolor("#444444")
        edges = ""

        if r == 0:
            edges = "TB"
            cell.set_linewidth(1.3)
            cell.set_text_props(weight="bold", color="#111111")
        else:
            if r == n_rows:
                edges += "B"
                cell.set_linewidth(1.3)
            elif group_size and r % group_size == 0:
                edges += "B"
                cell.set_linewidth(0.7)
            if c == 0:
                cell.set_text_props(weight="bold")
            if c == 1:
                edges += "R"
                cell.set_linewidth(0.7)
            if row_best_col.get(r - 1) == c:
                cell.set_text_props(weight="bold")

        cell.visible_edges = edges if edges else "open"

    ax.set_title(title, fontsize=11.5, weight="bold", pad=12)
    out = save_figure(fig, out_path)
    plt.close(fig)
    print(f"Đã lưu bảng ảnh tại: {out}")
    return out
