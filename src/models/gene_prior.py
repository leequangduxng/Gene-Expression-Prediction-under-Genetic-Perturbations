"""
Utilities for gene-level priors using a gene regulatory network (GRN) adjacency matrix.

Implements a Laplacian-based regularizer: Tr(W^T L W) which encourages similar decoder weights
for genes connected in the GRN. This is compact and efficient.
"""
from typing import Optional
import torch
import torch.nn as nn
import numpy as np


class GenePrior:
    """Holds adjacency and computes Laplacian regularization for a weight matrix.

    Usage:
        gp = GenePrior(adjacency_matrix)  # adjacency: numpy or torch (n_genes x n_genes)
        loss = gp.laplacian_regularizer(decoder_weight_matrix, weight=1e-3)
    """

    def __init__(self, adjacency: Optional[np.ndarray] = None, device: str = "cpu"):
        if adjacency is None:
            self.adj = None
            self.L = None
        else:
            if isinstance(adjacency, np.ndarray):
                adj = adjacency
                adj = adj.astype(np.float32)
                # ensure symmetric
                adj = (adj + adj.T) / 2.0
                deg = np.sum(adj, axis=1)
                L = np.diag(deg) - adj
                self.adj = torch.from_numpy(adj).to(device)
                self.L = torch.from_numpy(L).to(device)
            elif isinstance(adjacency, torch.Tensor):
                adj = adjacency.float()
                adj = (adj + adj.t()) / 2.0
                deg = torch.sum(adj, dim=1)
                L = torch.diag(deg) - adj
                self.adj = adj.to(device)
                self.L = L.to(device)
            else:
                raise ValueError("adjacency must be numpy array or torch tensor")

    def laplacian_regularizer(self, W: torch.Tensor, weight: float = 1e-3) -> torch.Tensor:
        """Compute Tr(W^T L W) where W is (n_genes x d) or (d x n_genes) depending on orientation.

        This returns a scalar tensor.
        """
        if self.L is None:
            raise ValueError("Adjacency / Laplacian not set in GenePrior")

        # Ensure W is (n_genes x d)
        if W.dim() == 2 and W.shape[0] == self.L.shape[0]:
            Wg = W
        elif W.dim() == 2 and W.shape[1] == self.L.shape[0]:
            Wg = W.t()
        else:
            raise ValueError(f"W shape {W.shape} incompatible with Laplacian size {self.L.shape}")

        # compute trace(W^T L W) = sum over d of (w_d^T L w_d)
        # using tensor ops: torch.trace(Wg.t() @ L @ Wg)
        # but compute efficiently
        WL = torch.matmul(self.L, Wg)
        loss = torch.sum(Wg * WL)
        return weight * loss
