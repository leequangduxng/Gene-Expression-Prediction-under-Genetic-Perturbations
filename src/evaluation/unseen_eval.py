"""
Evaluation helpers focused on unseen perturbations.

Functions:
- evaluate_unseen(model, dataloader, device): evaluate overall pearson & mse on provided dataloader
- evaluate_by_perturbation(model, dataloader, device, obs_perturb_col='perturbation'): compute metrics grouped by perturbation label

Returned structures are dictionaries for easy saving/printing.
"""
from typing import Dict, Any, Optional
import numpy as np
import torch
from torch.utils.data import DataLoader
from .metrics import pearson_per_gene, mean_pearson, mse, r2_score


def _forward_collect(model: torch.nn.Module, loader: DataLoader, device: str = "cpu"):
    model.eval()
    ys = []
    ypred = []
    obs_names = []
    perturbs = []
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            # condition handling if model expects cond
            if "perturb_idx" in batch and hasattr(model, "condition_dim"):
                pidx = batch["perturb_idx"].to(device)
                # create one-hot cond of length model.condition_dim if reasonable
                cond = None
                if getattr(model, "condition_dim", None) is not None:
                    numc = getattr(model, "condition_dim")
                    # if condition_dim equals number of perturbations this is fine; else use embedding in model
                    cond = torch.nn.functional.one_hot(pidx, num_classes=numc).float().to(device)
                out = model(x, cond) if cond is not None else model(x)
            else:
                out = model(x)
            recon = out["recon"].cpu().numpy()
            ys.append(x.cpu().numpy())
            ypred.append(recon)
            obs_names.extend(batch.get("obs_names", []))
            if "perturb_idx" in batch:
                perturbs.extend(batch["perturb_idx"].cpu().numpy().tolist())
            else:
                perturbs.extend([None] * recon.shape[0])
    ys = np.concatenate(ys, axis=0)
    ypred = np.concatenate(ypred, axis=0)
    return ys, ypred, obs_names, perturbs


def evaluate_unseen(model: torch.nn.Module, loader: DataLoader, device: str = "cpu") -> Dict[str, Any]:
    """Evaluate model on a dataloader and return global metrics."""
    ys, ypred, _, _ = _forward_collect(model, loader, device)
    per_gene = pearson_per_gene(ys, ypred)
    return {"mean_pearson": float(np.nanmean(per_gene)), "per_gene_pearson": per_gene, "mse": mse(ys, ypred), "r2": r2_score(ys, ypred)}


def evaluate_by_perturbation(model: torch.nn.Module, loader: DataLoader, device: str = "cpu", perturb_mapping: Optional[Dict[int, str]] = None) -> Dict[str, Any]:
    """Evaluate grouped by perturbation id present in the dataloader batches.

    Args:
        model: trained model
        loader: dataloader that yields 'perturb_idx' in batch
        perturb_mapping: optional dict mapping integer perturb_idx -> perturb_name
    Returns:
        dict mapping perturb_name -> metrics dict
    """
    ys_all, ypred_all, obs_names, perturbs = _forward_collect(model, loader, device)
    perturbs = np.array(perturbs)
    results = {}
    unique = np.unique(perturbs)
    for u in unique:
        if u is None:
            continue
        mask = perturbs == u
        if np.sum(mask) == 0:
            continue
        ys = ys_all[mask]
        ypred = ypred_all[mask]
        per_gene = pearson_per_gene(ys, ypred)
        name = perturb_mapping[u] if (perturb_mapping is not None and u in perturb_mapping) else str(int(u))
        results[name] = {"n_samples": int(np.sum(mask)), "mean_pearson": float(np.nanmean(per_gene)), "mse": float(mse(ys, ypred)), "r2_mean": float(np.mean(r2_score(ys, ypred)))}
    return results