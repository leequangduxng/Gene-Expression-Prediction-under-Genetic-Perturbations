"""
Dataset for gene expression profiles under perturbations.

Design goals:
- Read processed AnnData objects (h5ad) created by preprocessing.
- Accept a splits CSV or boolean masks stored in adata.obs to create train/val/test sets.
- Return dictionaries with torch tensors for model consumption.

Expected fields in `adata.obs`:
- 'perturbation' (categorical or string) -- required
- optional covariates (e.g. 'cell_type')

If the processed AnnData stores a `var['gene_symbols']` or you pass an explicit gene list, features will be re-ordered accordingly.
"""
from typing import Optional, Sequence, List, Dict, Any
import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
import anndata as ad


class PerturbationDataset(Dataset):
    """Torch Dataset for single-cell / bulk gene expression with perturbation labels.

    Usage:
        ds = PerturbationDataset.from_processed_h5ad(
            processed_path="data/processed/norm_log1p.h5ad",
            split_csv="data/splits/train.csv",
            gene_list="data/gene_metadata/gene_list.txt"
        )
    """

    def __init__(
        self,
        X: np.ndarray,
        perturb_labels: Sequence[Any],
        cell_covariates: Optional[pd.DataFrame] = None,
        obs_names: Optional[Sequence[str]] = None,
        gene_names: Optional[Sequence[str]] = None,
        transforms=None,
    ) -> None:
        assert X.ndim == 2, "X must be 2D (n_cells x n_genes)"
        self.X = X.astype(np.float32)
        self.perturb_labels = list(perturb_labels)
        self.cell_covariates = cell_covariates
        self.obs_names = list(obs_names) if obs_names is not None else [str(i) for i in range(self.X.shape[0])]
        self.gene_names = list(gene_names) if gene_names is not None else [str(i) for i in range(self.X.shape[1])]
        self.transforms = transforms

        # Build mapping from perturbation to integer label
        unique_pert = sorted(list(pd.Categorical(self.perturb_labels).categories))
        self.perturb_to_idx = {p: i for i, p in enumerate(unique_pert)}
        self.idx_to_perturb = {i: p for p, i in self.perturb_to_idx.items()}
        self.perturb_indices = [self.perturb_to_idx[p] for p in self.perturb_labels]

    @property
    def n_cells(self) -> int:
        return self.X.shape[0]

    @property
    def n_genes(self) -> int:
        return self.X.shape[1]

    @classmethod
    def from_processed_h5ad(
        cls,
        processed_path: str,
        split_csv: Optional[str] = None,
        split_name: Optional[str] = None,
        gene_list: Optional[str] = None,
        subset_idx: Optional[Sequence[int]] = None,
    ) -> "PerturbationDataset":
        """Construct dataset from a processed h5ad file.

        Args:
            processed_path: path to processed AnnData (.h5ad)
            split_csv: optional csv listing obs_names to include (single-column file or with header 'obs_name')
            split_name: optional column name in adata.obs that marks selection (boolean mask or labels)
            gene_list: optional path to a text file listing genes in desired order (one per line)
            subset_idx: optional list/array of integer indices (row indices) to subset
        """
        if not os.path.exists(processed_path):
            raise FileNotFoundError(f"Processed file not found: {processed_path}")

        adata = ad.read_h5ad(processed_path)

        # Determine subset by split_csv or split_name or subset_idx
        if split_csv is not None and os.path.exists(split_csv):
            df = pd.read_csv(split_csv, header=0)
            # Try to infer column with obs names
            if "obs_name" in df.columns:
                obs_to_keep = df["obs_name"].astype(str).tolist()
            elif df.shape[1] == 1:
                obs_to_keep = df.iloc[:, 0].astype(str).tolist()
            else:
                # fallback: expecting index is obs_names
                obs_to_keep = df.index.astype(str).tolist()

            mask = adata.obs_names.isin(obs_to_keep)
            X = adata[mask].X.copy()
            obs_names = adata[mask].obs_names.tolist()
            obs_df = adata[mask].obs.copy()
        elif split_name is not None and split_name in adata.obs:
            # split_name may be a boolean or category mask
            mask = adata.obs[split_name].astype(bool).values
            X = adata[mask].X.copy()
            obs_names = adata[mask].obs_names.tolist()
            obs_df = adata[mask].obs.copy()
        elif subset_idx is not None:
            X = adata[subset_idx].X.copy()
            obs_names = adata[subset_idx].obs_names.tolist()
            obs_df = adata[subset_idx].obs.copy()
        else:
            # use all
            X = adata.X.copy()
            obs_names = adata.obs_names.tolist()
            obs_df = adata.obs.copy()

        # Gene ordering
        gene_names = None
        if gene_list is not None and os.path.exists(gene_list):
            with open(gene_list, "r") as fh:
                desired_genes = [g.strip() for g in fh if g.strip()]
            var_names = list(adata.var_names)
            # find intersection preserving desired order
            chosen = [g for g in desired_genes if g in var_names]
            if len(chosen) == 0:
                raise ValueError("No genes from gene_list were found in adata.var_names")
            gene_idx = [var_names.index(g) for g in chosen]
            X = X[:, gene_idx]
            gene_names = chosen
        else:
            gene_names = list(adata.var_names)

        # perturbation label detection
        if "perturbation" in obs_df.columns:
            perturb = obs_df["perturbation"].astype(str).tolist()
        elif "perturb" in obs_df.columns:
            perturb = obs_df["perturb"].astype(str).tolist()
        elif "treatment" in obs_df.columns:
            perturb = obs_df["treatment"].astype(str).tolist()
        else:
            # if no perturbation column found, create a default single-label
            perturb = ["control"] * X.shape[0]

        # optional covariates DataFrame (drop obs_names and perturbation)
        covariates = obs_df.drop(columns=[c for c in ["perturbation", "perturb", "treatment"] if c in obs_df.columns], errors="ignore")

        # Convert sparse matrices if necessary
        if hasattr(X, "toarray"):
            X = X.toarray()

        return cls(
            X=X,
            perturb_labels=perturb,
            cell_covariates=covariates.reset_index(drop=True) if covariates.shape[0] > 0 else None,
            obs_names=obs_names,
            gene_names=gene_names,
        )

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx):
        x = self.X[idx]
        x_tensor = torch.from_numpy(x)
        p_idx = int(self.perturb_indices[idx])
        item = {
            "x": x_tensor,
            "perturb_idx": torch.tensor(p_idx, dtype=torch.long),
            "obs_name": self.obs_names[idx],
        }
        # include covariates if present
        if self.cell_covariates is not None:
            # return covariates as numpy (caller should convert/encode as needed)
            cov_row = self.cell_covariates.iloc[idx].to_dict()
            item["covariates"] = cov_row

        if self.transforms is not None:
            item = self.transforms(item)

        return item