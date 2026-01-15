import torch
import pytest

from src.models.vae import VAE
from src.models.conditional_vae import ConditionalVAE


def test_vae_forward():
    batch_size = 8
    input_dim = 100
    latent_dim = 16

    model = VAE(input_dim=input_dim, latent_dim=latent_dim)
    x = torch.randn(batch_size, input_dim)

    out = model(x)

    assert "recon" in out
    assert "mu" in out
    assert "logvar" in out

    assert out["recon"].shape == (batch_size, input_dim)
    assert out["mu"].shape == (batch_size, latent_dim)
    assert out["logvar"].shape == (batch_size, latent_dim)


def test_cvae_forward():
    batch_size = 8
    input_dim = 100
    latent_dim = 16
    n_perturb = 5

    model = ConditionalVAE(
        input_dim=input_dim,
        latent_dim=latent_dim,
        n_conditions=n_perturb
    )

    x = torch.randn(batch_size, input_dim)
    cond = torch.randint(0, n_perturb, (batch_size,))

    out = model(x, cond)

    assert out["recon"].shape == (batch_size, input_dim)
    assert out["mu"].shape == (batch_size, latent_dim)
