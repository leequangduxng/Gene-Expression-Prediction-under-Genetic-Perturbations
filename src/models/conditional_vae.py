"""
Conditional VAE supporting simple 'concat' and FiLM conditioning.
"""
from typing import Sequence, Tuple, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F


class FiLMLayer(nn.Module):
    """FiLM conditioning layer: produces scale and shift from condition vector and applies to activations."""

    def __init__(self, cond_dim: int, activation_dim: int):
        super().__init__()
        self.fc = nn.Linear(cond_dim, activation_dim * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: (batch, activation_dim)
        # cond: (batch, cond_dim)
        params = self.fc(cond)
        gamma, beta = params.chunk(2, dim=-1)
        return gamma * x + beta


class ConditionalVAE(nn.Module):
    """Conditional VAE which injects condition at encoder and decoder.

    Simple implementation supports 'concat' or 'film' injection.
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 64,
        condition_dim: int = 32,
        encoder_hidden_sizes: Sequence[int] = (1024, 512),
        decoder_hidden_sizes: Sequence[int] = (512, 1024),
        activation: str = "relu",
        condition_injection: str = "concat",  # 'concat' or 'film'
        dropout: float = 0.0,
        use_batchnorm: bool = False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.condition_dim = condition_dim
        self.condition_injection = condition_injection

        # For concat, encoder input becomes input_dim + condition_dim
        enc_input = input_dim + condition_dim if condition_injection == "concat" else input_dim
        enc_sizes = [enc_input] + list(encoder_hidden_sizes)
        self.encoder = build_mlp(enc_sizes, activation=activation, use_batchnorm=use_batchnorm, dropout=dropout)
        last_enc = enc_sizes[-1]
        self.fc_mu = nn.Linear(last_enc, latent_dim)
        self.fc_logvar = nn.Linear(last_enc, latent_dim)

        # decoder will receive z (latent) optionally concatenated with cond
        dec_input = latent_dim + condition_dim if condition_injection == "concat" else latent_dim
        self.decoder = build_mlp([dec_input] + list(decoder_hidden_sizes), activation=activation, use_batchnorm=use_batchnorm, dropout=dropout)
        self.fc_out = nn.Linear(decoder_hidden_sizes[-1], input_dim)

        # condition embedding (e.g., for perturbation ids)
        self.condition_embedding = nn.Linear(condition_dim, condition_dim) if condition_injection == "film" else None
        # FiLM layers for encoder and decoder if film injection
        if condition_injection == "film":
            self.encoder_film = nn.ModuleList([FiLMLayer(condition_dim, h) for h in encoder_hidden_sizes])
            self.decoder_film = nn.ModuleList([FiLMLayer(condition_dim, h) for h in decoder_hidden_sizes])
        else:
            self.encoder_film = None
            self.decoder_film = None

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode(self, x: torch.Tensor, cond: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.condition_injection == "concat":
            assert cond is not None
            enc_input = torch.cat([x, cond], dim=-1)
            h = self.encoder(enc_input)
        elif self.condition_injection == "film":
            h = x
            # pass through MLP layers of encoder manually to apply FiLM at each hidden layer
            i = 0
            for layer in self.encoder:
                h = layer(h)
                # apply film after activation if appropriate
                if isinstance(layer, nn.ReLU) or isinstance(layer, nn.GELU) or isinstance(layer, nn.ELU):
                    if self.encoder_film is not None and i < len(self.encoder_film):
                        h = self.encoder_film[i](h, cond)
                        i += 1
        else:
            h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, cond: torch.Tensor = None) -> torch.Tensor:
        if self.condition_injection == "concat":
            assert cond is not None
            dec_in = torch.cat([z, cond], dim=-1)
            h = self.decoder(dec_in)
        elif self.condition_injection == "film":
            h = z
            i = 0
            for layer in self.decoder:
                h = layer(h)
                if isinstance(layer, nn.ReLU) or isinstance(layer, nn.GELU) or isinstance(layer, nn.ELU):
                    if self.decoder_film is not None and i < len(self.decoder_film):
                        h = self.decoder_film[i](h, cond)
                        i += 1
        else:
            h = self.decoder(z)
        out = self.fc_out(h)
        return out

    def forward(self, x: torch.Tensor, cond: torch.Tensor = None) -> Dict[str, torch.Tensor]:
        mu, logvar = self.encode(x, cond)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, cond)
        return {"recon": recon, "mu": mu, "logvar": logvar, "z": z}