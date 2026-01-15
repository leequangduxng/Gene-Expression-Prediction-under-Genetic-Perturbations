"""
Vanilla VAE implementation (MLP encoder/decoder) suitable for gene expression.
"""
from typing import Sequence, Tuple, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_mlp(layer_sizes: Sequence[int], activation: str = "relu", use_batchnorm: bool = False, dropout: float = 0.0) -> nn.Sequential:
    layers = []
    for i in range(len(layer_sizes) - 1):
        in_f, out_f = layer_sizes[i], layer_sizes[i + 1]
        layers.append(nn.Linear(in_f, out_f))
        if use_batchnorm:
            layers.append(nn.BatchNorm1d(out_f))
        if activation.lower() == "relu":
            layers.append(nn.ReLU())
        elif activation.lower() == "gelu":
            layers.append(nn.GELU())
        elif activation.lower() == "elu":
            layers.append(nn.ELU())
        else:
            layers.append(nn.ReLU())
        if dropout and dropout > 0:
            layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class VAE(nn.Module):
    """A simple MLP VAE.

    Encoder: input_dim -> ... -> latent_dim (mu, logvar)
    Decoder: latent_dim -> ... -> input_dim (reconstruction)
    """

    def __init__(self, input_dim: int, latent_dim: int = 64, encoder_hidden_sizes: Sequence[int] = (1024, 512), decoder_hidden_sizes: Sequence[int] = (512, 1024), activation: str = "relu", dropout: float = 0.0, use_batchnorm: bool = False):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        enc_sizes = [input_dim] + list(encoder_hidden_sizes)
        dec_sizes = [latent_dim] + list(decoder_hidden_sizes) + [input_dim]

        self.encoder = build_mlp(enc_sizes, activation=activation, use_batchnorm=use_batchnorm, dropout=dropout)

        # final layers for mu and logvar
        last_enc = enc_sizes[-1]
        self.fc_mu = nn.Linear(last_enc, latent_dim)
        self.fc_logvar = nn.Linear(last_enc, latent_dim)

        # decoder
        self.decoder = build_mlp([latent_dim] + list(decoder_hidden_sizes), activation=activation, use_batchnorm=use_batchnorm, dropout=dropout)
        self.fc_out = nn.Linear(decoder_hidden_sizes[-1], input_dim)

        # initialization
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.decoder(z)
        out = self.fc_out(h)
        return out

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return {"recon": recon, "mu": mu, "logvar": logvar, "z": z}

    def generate(self, n: int = 1, device: str = "cpu") -> torch.Tensor:
        z = torch.randn(n, self.latent_dim, device=device)
        return self.decode(z)