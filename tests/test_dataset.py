import torch
import numpy as np
import pytest

from src.datasets.perturbation_dataset import PerturbationDataset


def test_dataset_basic_properties(tmp_path):
    # fake data
    X = np.random.randn(100, 50).astype(np.float32)
    perturb = np.random.randint(0, 5, size=100)

    ds = PerturbationDataset(
        X=torch.tensor(X),
        perturbations=perturb,
        obs_names=[f"cell{i}" for i in range(100)]
    )

    assert len(ds) == 100
    assert ds.n_genes == 50
    assert ds.n_perturbations == 5


def test_dataset_getitem():
    X = np.random.randn(10, 20).astype(np.float32)
    perturb = np.arange(10)

    ds = PerturbationDataset(
        X=torch.tensor(X),
        perturbations=perturb
    )

    item = ds[0]
    assert "x" in item
    assert "perturb_idx" in item
    assert item["x"].shape[0] == 20
    assert isinstance(item["perturb_idx"], int)
