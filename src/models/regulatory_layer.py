"""
A linear layer that applies a binary mask derived from a regulatory adjacency matrix
so that only permitted connections are learnable/active.

Optionally supports a learnable mask (gating) that is regularized with L1.
"""
from typing import Optional
import torch
import torch.nn as nn


class RegulatoryLinear(nn.Module):
    """Linear layer with a fixed binary mask applied to weights.

    Args:
        in_features: input dimension
        out_features: output dimension (e.g., n_genes)
        mask: binary mask tensor of shape (out_features, in_features) or None
        bias: whether to include bias
        learnable_mask: if True, initialize a real-valued mask parameter which is sigmoid-ed and multiplied
                        with the base mask. This allows the model to learn to turn edges on/off (with extra reg).
    """

    def __init__(self, in_features: int, out_features: int, mask: Optional[torch.Tensor] = None, bias: bool = True, learnable_mask: bool = False, device: str = "cpu"):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)

        if mask is not None:
            mask_t = mask.float().to(device)
            assert mask_t.shape == (out_features, in_features), "mask must match (out_features, in_features)"
            self.register_buffer("mask", mask_t)
        else:
            self.register_buffer("mask", torch.ones(out_features, in_features, device=device))

        self.learnable_mask = learnable_mask
        if learnable_mask:
            # initialize logits so sigmoid(logit) ~ mask (if mask 0/1, set logits large +/-)
            init_logits = torch.log(self.mask + 1e-6) - torch.log(1 - self.mask + 1e-6)
            self.mask_logits = nn.Parameter(init_logits)
        else:
            self.register_parameter("mask_logits", None)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.learnable_mask:
            m = torch.sigmoid(self.mask_logits) * self.mask
        else:
            m = self.mask
        w = self.weight * m
        return F.linear(input, w, self.bias)

    def l1_mask_regularization(self) -> Optional[torch.Tensor]:
        if not self.learnable_mask:
            return None
        # encourage sparsity on the learned mask (after sigmoid)
        m = torch.sigmoid(self.mask_logits)
        return torch.sum(torch.abs(m))


# Note: import math and F
import math
import torch.nn.functional as F
