"""
Common metrics for gene expression prediction.
- pearson_per_gene: returns array of Pearson r for each gene
- mean_pearson: average across genes (ignores NaNs)
- mse: mean squared error
- r2_score: coefficient of determination per gene or averaged
"""
from typing import Tuple
import numpy as np
from scipy.stats import pearsonr


def pearson_per_gene(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Compute Pearson correlation per gene (column-wise).

    Args:
        y_true: (n_samples, n_genes)
        y_pred: (n_samples, n_genes)
    Returns:
        array shape (n_genes,) with Pearson r (NaN where undefined)
    """
    assert y_true.shape == y_pred.shape, "y_true and y_pred must have same shape"
    n_genes = y_true.shape[1]
    rs = np.zeros(n_genes, dtype=float)
    for g in range(n_genes):
        try:
            r, _ = pearsonr(y_true[:, g], y_pred[:, g])
        except Exception:
            r = np.nan
        rs[g] = r
    return rs


def mean_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    rs = pearson_per_gene(y_true, y_pred)
    return float(np.nanmean(rs))


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Return per-gene R^2 values (and can average externally)."""
    assert y_true.shape == y_pred.shape
    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    ss_tot = np.sum((y_true - np.mean(y_true, axis=0)) ** 2, axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        r2 = 1 - ss_res / ss_tot
    r2[np.isnan(r2)] = 0.0
    return r2
