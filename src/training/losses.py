"""
Loss functions for training VAEs and conditional VAEs.
Includes reconstruction (MSE), KL divergence, and helpers to incorporate GenePrior.
"""
from typing import Dict, Optional
import torch
import torch.nn.functional as F


def reconstruction_mse(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error per batch (averaged)."""
    return F.mse_loss(recon, target, reduction="mean")


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor, reduction: str = "sum") -> torch.Tensor:
    """KL divergence between N(mu, sigma^2) and standard normal.

    Returns sum over latent dims by default (useful for weighting by batch).
    """
    # elementwise KL: -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    if reduction == "sum":
        return torch.sum(kl)
    elif reduction == "mean":
        return torch.mean(kl)
    else:
        return kl


def vae_loss(recon: torch.Tensor, target: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, kl_weight: float = 1.0, gene_prior=None, prior_weight: float = 0.0) -> Dict[str, torch.Tensor]:
    """Compute VAE loss dict with recon, kl, and optional gene prior reg.

    Args:
        recon: reconstructed outputs (batch x genes)
        target: ground truth (batch x genes)
        mu, logvar: latent parameters (batch x latent_dim)
        kl_weight: scaling for KL term
        gene_prior: GenePrior object or None
        prior_weight: scaling for gene prior
    Returns:
        dict with keys 'loss', 'recon', 'kl', 'prior' (if applicable)
    """
    recon_loss = reconstruction_mse(recon, target)
    kl_loss = kl_divergence(mu, logvar, reduction="sum") / max(1, recon.shape[0])  # per-batch average
    total = recon_loss + kl_weight * kl_loss
    prior_loss = torch.tensor(0.0, device=recon.device)
    # if gene_prior provided, expect decoder final linear weight accessible via attribute 'decoder_out_weight' or 'fc_out'
    if gene_prior is not None and prior_weight > 0.0:
        # try several common places for weight matrix
        W = None
        if hasattr(gene_prior, "laplacian_regularizer"):
            # model may expose fc_out weight as model.fc_out.weight (out_features, hidden)
            # Laplacian expects (n_genes x d) or its transpose; we will try to find weight with genes dim
            # assume caller passes the decoder weight matrix explicitly in gene_prior call
            try:
                # allow gene_prior to be a tuple (GenePrior, weight_matrix)
                gp_obj, W = gene_prior
                prior_loss = gp_obj.laplacian_regularizer(W, weight=prior_weight)
            except Exception:
                prior_loss = torch.tensor(0.0, device=recon.device)
        total = total + prior_loss
    return {"loss": total, "recon": recon_loss, "kl": kl_loss, "prior": prior_loss}
