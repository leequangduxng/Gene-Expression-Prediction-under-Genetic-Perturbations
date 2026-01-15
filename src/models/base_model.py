"""
Base model utilities for saving/loading and common helpers.
"""
from typing import Any, Dict
import os
import json
import torch
import torch.nn as nn


class BaseModel(nn.Module):
    """Base class that implements save/load and config bookkeeping."""

    def __init__(self, config: Dict[str, Any] = None):
        super().__init__()
        self.config = config or {}

    def save(self, path: str, optimizer: torch.optim.Optimizer = None, epoch: int = None) -> None:
        """Save model state dict + optional optimizer + metadata."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "model_state": self.state_dict(),
            "config": self.config,
        }
        if optimizer is not None:
            payload["optimizer_state"] = optimizer.state_dict()
        if epoch is not None:
            payload["epoch"] = epoch
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, map_location: str = "cpu") -> "BaseModel":
        """Load model from path. Caller must instantiate the correct class, then call this to load weights.

        Typical usage:
            model = VAE(config)
            model = model.load_state_dict_from_file(checkpoint_path)
        """
        data = torch.load(path, map_location=map_location)
        return data