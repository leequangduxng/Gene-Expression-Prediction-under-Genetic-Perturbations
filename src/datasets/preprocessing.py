"""
Preprocessing utilities that read raw data and produce processed anndata files.

This module is intentionally lightweight and uses Scanpy's APIs where appropriate.
"""
from typing import Dict
import logging
import os
import anndata as ad
import scanpy as sc
import pandas as pd

logger = logging.getLogger(__name__)


def preprocess_and_save(config: Dict):
    """Preprocess raw data according to the dataset config dict and save an h5ad.

    Args:
        config: dictionary following configs/dataset/*.yaml structure.
    Returns:
        path to processed file
    """
    raw_path = config.get("raw_path")
    processed_path = config.get("processed_path")
    if raw_path is None or processed_path is None:
        raise ValueError("Both 'raw_path' and 'processed_path' must be specified in config")

    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"raw_path not found: {raw_path}")

    logger.info(f"Reading raw data from {raw_path}")
    adata = sc.read_h5ad(raw_path)

    pp = config.get("preprocessing", {})

    # filtering
    min_counts = pp.get("filter_cells_min_counts")
    if min_counts is not None:
        sc.pp.filter_cells(adata, min_counts=int(min_counts))

    min_cells = pp.get("filter_genes_min_cells")
    if min_cells is not None:
        sc.pp.filter_genes(adata, min_cells=int(min_cells))

    # normalization
    if pp.get("normalize_total") is not None:
        target = float(pp.get("normalize_total"))
        sc.pp.normalize_total(adata, target_sum=target)

    if pp.get("log1p", False):
        sc.pp.log1p(adata)

    # highly variable genes
    hvg = pp.get("highly_variable_genes", {})
    if hvg.get("use_hvg"):
        n_top = int(hvg.get("n_top_genes"))
        sc.pp.highly_variable_genes(adata, n_top_genes=n_top, flavor="seurat_v3")
        adata = adata[:, adata.var["highly_variable"]].copy()

    # Save gene list if requested
    gene_list_path = config.get("gene_list")
    if gene_list_path is not None:
        os.makedirs(os.path.dirname(gene_list_path), exist_ok=True)
        with open(gene_list_path, "w") as fh:
            for g in adata.var_names:
                fh.write(f"{g}\n")

    # Save processed adata
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    logger.info(f"Writing processed data to {processed_path}")
    adata.write_h5ad(processed_path)

    return processed_path