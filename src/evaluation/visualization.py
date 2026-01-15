"""
Simple visualization helpers using matplotlib and seaborn.
"""
from typing import Sequence, Optional
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def plot_gene_scatter(y_true: np.ndarray, y_pred: np.ndarray, gene_idx: int = 0, title: Optional[str] = None, show: bool = True, ax=None):
    """Scatter plot of true vs predicted expression for a single gene."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 4))
    ax.scatter(y_true[:, gene_idx], y_pred[:, gene_idx], alpha=0.5)
    ax.set_xlabel("True expression")
    ax.set_ylabel("Predicted expression")
    if title is not None:
        ax.set_title(title)
    lims = [np.nanmin(np.concatenate([y_true[:, gene_idx], y_pred[:, gene_idx]])), np.nanmax(np.concatenate([y_true[:, gene_idx], y_pred[:, gene_idx]]))]
    ax.plot(lims, lims, linestyle='--', linewidth=1, color='gray')
    if show:
        plt.show()
    return ax


def plot_pearson_heatmap(per_gene_pearson: Sequence[float], gene_names: Optional[Sequence[str]] = None, top_n: int = 50, figsize: tuple = (8, 6), show: bool = True):
    """Plot a heatmap (bar-like) of top_n genes by Pearson correlation.

    Args:
        per_gene_pearson: array-like of pearson r per gene
        gene_names: optional list of gene names matching order
    """
    arr = np.array(per_gene_pearson)
    order = np.argsort(-np.nan_to_num(arr))[:top_n]
    vals = arr[order]
    names = [gene_names[i] if gene_names is not None else str(i) for i in order]
    fig, ax = plt.subplots(figsize=figsize)
    sns.barplot(x=vals, y=names, ax=ax)
    ax.set_xlabel("Pearson r")
    ax.set_ylabel("Gene")
    ax.set_title(f"Top {top_n} genes by Pearson")
    plt.tight_layout()
    if show:
        plt.show()
    return ax
