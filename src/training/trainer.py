"""
Training loop for VAE models with evaluation. Lightweight and dependency-free.
"""
from typing import Any, Dict, Optional, Tuple
import os
import time
import numpy as np
from loguru import logger
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader
from scipy.stats import pearsonr

from ..models import VAE, ConditionalVAE
from .losses import vae_loss
from .callbacks import ModelCheckpoint, EarlyStopping


class Trainer:
    def __init__(self, model: torch.nn.Module, device: str = "cpu", lr: float = 1e-3, weight_decay: float = 0.0, ckpt_dir: str = "results/checkpoints", ckpt_monitor: str = "val/pearson", save_best_only: bool = True, max_checkpoints: int = 5):
        self.model = model.to(device)
        self.device = device
        self.optimizer = Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.ckpt_dir = ckpt_dir
        self.checkpointer = ModelCheckpoint(ckpt_dir, monitor=ckpt_monitor, save_best_only=save_best_only, max_checkpoints=max_checkpoints, higher_is_better=True)
        self.early_stopper = None

    def set_early_stopping(self, patience: int = 20, min_delta: float = 1e-4, higher_is_better: bool = True):
        self.early_stopper = EarlyStopping(patience=patience, min_delta=min_delta, higher_is_better=higher_is_better)

    def train(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None, num_epochs: int = 100, kl_weight: float = 1.0, gene_prior: Optional[Any] = None, prior_weight: float = 0.0, scheduler: Optional[Any] = None, start_epoch: int = 1):
        best_val = -float("inf")
        for epoch in range(start_epoch, num_epochs + 1):
            t0 = time.time()
            self.model.train()
            train_losses = []
            for batch in train_loader:
                x = batch["x"].to(self.device)
                if "perturb_idx" in batch and hasattr(self.model, "condition_dim"):
                    # create simple one-hot condition if necessary
                    pidx = batch["perturb_idx"].to(self.device)
                    cond = torch.nn.functional.one_hot(pidx, num_classes=getattr(self.model, "condition_dim", 32)).float().to(self.device) if self.model.condition_dim is not None else None
                    out = self.model(x, cond) if cond is not None else self.model(x)
                else:
                    out = self.model(x)
                loss_dict = vae_loss(out["recon"], x, out["mu"], out["logvar"], kl_weight=kl_weight, gene_prior=gene_prior, prior_weight=prior_weight)
                loss = loss_dict["loss"]
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                self.optimizer.step()
                train_losses.append(loss.item())

            # scheduler step if provided
            if scheduler is not None:
                try:
                    scheduler.step()
                except Exception:
                    pass

            train_epoch_loss = np.mean(train_losses)
            logger.info(f"Epoch {epoch} train_loss={train_epoch_loss:.6f} time={time.time()-t0:.1f}s")

            # validation
            if val_loader is not None:
                val_metrics = self.evaluate(val_loader)
                val_score = val_metrics.get("pearson", -float("inf"))
                logger.info(f"Epoch {epoch} val pearson={val_score:.4f}")
                # checkpoint
                self.checkpointer.save(self.model, self.optimizer, epoch, val_score)

                # early stopping
                if self.early_stopper is not None:
                    stop = self.early_stopper.step(val_score)
                    if stop:
                        logger.info(f"Early stopping at epoch {epoch}")
                        break

                if val_score > best_val:
                    best_val = val_score

        return best_val

    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        ys = []
        ypred = []
        with torch.no_grad():
            for batch in loader:
                x = batch["x"].to(self.device)
                if "perturb_idx" in batch and hasattr(self.model, "condition_dim"):
                    pidx = batch["perturb_idx"].to(self.device)
                    cond = torch.nn.functional.one_hot(pidx, num_classes=getattr(self.model, "condition_dim", 32)).float().to(self.device) if self.model.condition_dim is not None else None
                    out = self.model(x, cond) if cond is not None else self.model(x)
                else:
                    out = self.model(x)
                recon = out["recon"].cpu().numpy()
                ys.append(x.cpu().numpy())
                ypred.append(recon)
        ys = np.concatenate(ys, axis=0)
        ypred = np.concatenate(ypred, axis=0)
        # compute per-gene Pearson and average
        n_genes = ys.shape[1]
        pears = []
        for g in range(n_genes):
            try:
                r, _ = pearsonr(ys[:, g], ypred[:, g])
            except Exception:
                r = 0.0
            pears.append(r)
        mean_pearson = float(np.nanmean(pears))
        # compute MSE
        mse = float(np.mean((ys - ypred) ** 2))
        return {"pearson": mean_pearson, "mse": mse}
