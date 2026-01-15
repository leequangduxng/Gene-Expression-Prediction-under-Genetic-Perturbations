import numpy as np
import torch

from src.evaluation.metrics import pearson_corr, mse, r2_score


def test_mse_zero():
    y_true = torch.randn(20, 10)
    y_pred = y_true.clone()

    val = mse(y_true, y_pred)
    assert torch.isclose(val, torch.tensor(0.0))


def test_pearson_identity():
    y = torch.randn(50, 30)
    corr = pearson_corr(y, y)

    # average Pearson over genes should be ~1
    assert corr > 0.99


def test_r2_perfect_prediction():
    y_true = np.random.randn(100, 20)
    y_pred = y_true.copy()

    r2 = r2_score(y_true, y_pred)
    assert r2 > 0.99
