"""
Utilities to create PyTorch DataLoaders from processed datasets.

Assumes `PerturbationDataset.from_processed_h5ad` is used to instantiate per-split datasets.
"""
from typing import Tuple
import math
import torch
from torch.utils.data import DataLoader
import pandas as pd
import os


def _default_collate(batch):
    """Simple collate that stacks 'x' and 'perturb_idx' into tensors and keeps other fields in lists/dicts."""
    xs = [b["x"] for b in batch]
    x = torch.stack(xs, dim=0)
    p = torch.stack([b["perturb_idx"] for b in batch], dim=0)

    batch_out = {
        "x": x,
        "perturb_idx": p,
        "obs_names": [b["obs_name"] for b in batch],
    }
    # include covariates if present for the first item
    if "covariates" in batch[0]:
        batch_out["covariates"] = [b.get("covariates", None) for b in batch]
    return batch_out


def get_dataloaders(
    processed_h5ad: str,
    splits: Dict[str, str],
    batch_size: int = 128,
    num_workers: int = 4,
    shuffle_train: bool = True,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/val/test DataLoaders.

    Args:
        processed_h5ad: path to processed h5ad file
        splits: dict with keys 'train', 'val', 'test' mapping to CSV files listing obs_names per split
        batch_size: batch size
    Returns:
        (train_loader, val_loader, test_loader)
    """
    from .perturbation_dataset import PerturbationDataset

    # Instantiate datasets for each split
    loaders = {}
    for split_name in ["train", "val", "test"]:
        csv_path = splits.get(split_name)
        if csv_path is None:
            # if no split provided, use entire dataset for that split (not recommended)
            csv_path = None
        ds = PerturbationDataset.from_processed_h5ad(
            processed_path=processed_h5ad,
            split_csv=csv_path,
        )
        if split_name == "train":
            shuffle = shuffle_train
        else:
            shuffle = False

        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=_default_collate,
        )
        loaders[split_name] = loader

    return loaders["train"], loaders["val"], loaders["test"]
