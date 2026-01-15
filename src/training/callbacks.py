"""
Simple callbacks: ModelCheckpoint and EarlyStopping.
"""
from typing import Optional
import os
import shutil
import torch


class ModelCheckpoint:
    """Save model checkpoints. Keeps only the top-k based on monitored metric (higher_is_better flag)."""

    def __init__(self, dirname: str, monitor: str = "val/pearson", save_best_only: bool = True, max_checkpoints: int = 5, higher_is_better: bool = True):
        os.makedirs(dirname, exist_ok=True)
        self.dirname = dirname
        self.monitor = monitor
        self.save_best_only = save_best_only
        self.max_checkpoints = max_checkpoints
        self.higher_is_better = higher_is_better
        self._saved = []  # list of (score, path)

    def _should_save(self, score: float) -> bool:
        if not self.save_best_only:
            return True
        if len(self._saved) < self.max_checkpoints:
            return True
        # compare to worst saved
        if self.higher_is_better:
            worst = min(self._saved, key=lambda x: x[0])[0]
            return score > worst
        else:
            worst = max(self._saved, key=lambda x: x[0])[0]
            return score < worst

    def save(self, model: torch.nn.Module, optimizer: Optional[torch.optim.Optimizer], epoch: int, score: float, prefix: str = "ckpt") -> None:
        path = os.path.join(self.dirname, f"{prefix}_epoch{epoch:03d}_score{score:.4f}.pt")
        torch.save({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict() if optimizer is not None else None, "epoch": epoch, "score": score}, path)
        self._saved.append((score, path))
        # prune if more than max_checkpoints
        if len(self._saved) > self.max_checkpoints:
            # remove worst
            if self.higher_is_better:
                worst = min(self._saved, key=lambda x: x[0])
            else:
                worst = max(self._saved, key=lambda x: x[0])
            try:
                os.remove(worst[1])
            except Exception:
                pass
            self._saved.remove(worst)


class EarlyStopping:
    """Early stopping that monitors a metric and stops when no improvement for 'patience' checks."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4, higher_is_better: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.higher_is_better = higher_is_better
        self.best_score = None
        self.wait = 0
        self.stopped = False

    def step(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            self.wait = 0
            return False
        improved = (score - self.best_score) > self.min_delta if self.higher_is_better else (self.best_score - score) > self.min_delta
        if improved:
            self.best_score = score
            self.wait = 0
            return False
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped = True
                return True
            return False