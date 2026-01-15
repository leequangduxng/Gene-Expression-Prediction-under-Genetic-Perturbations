"""
Entry point for training experiments.
Example:
    python -m src.experiments.run_train \
        --config configs/default.yaml \
        --override training.epochs=200 model.latent_dim=64
"""
import os
import torch
from torch.utils.data import DataLoader

from src.utils.seed import set_seed
from src.utils.logger import setup_logger
from src.utils.config import load_config, merge_configs, parse_cli_overrides
from src.datasets.dataloader import create_dataloader
from src.models import VAE, ConditionalVAE, GenePrior
from src.training import Trainer


def build_model(cfg):
    mcfg = cfg.model
    if mcfg.name.lower() == "vae":
        return VAE(**mcfg.params)
    elif mcfg.name.lower() in ["cvae", "conditional_vae"]:
        return ConditionalVAE(**mcfg.params)
    else:
        raise ValueError(f"Unknown model {mcfg.name}")


def main():
    cfg = load_config("configs/default.yaml")
    overrides = parse_cli_overrides()
    cfg = merge_configs(cfg, overrides)

    set_seed(cfg.training.seed)
    logger = setup_logger(cfg.training.log_file)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Dataloaders
    train_loader = create_dataloader(cfg.dataset, split="train")
    val_loader = create_dataloader(cfg.dataset, split="val")

    # Model
    model = build_model(cfg)

    # Optional gene prior
    gene_prior = None
    if cfg.model.get("use_gene_prior", False):
        gene_prior = GenePrior(cfg.model.prior_adjacency, device=device)

    trainer = Trainer(
        model=model,
        device=device,
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
        ckpt_dir=cfg.training.ckpt_dir,
    )
    trainer.set_early_stopping(patience=cfg.training.patience)

    best = trainer.train(
        train_loader,
        val_loader=val_loader,
        num_epochs=cfg.training.epochs,
        kl_weight=cfg.training.kl_weight,
        gene_prior=gene_prior,
        prior_weight=cfg.training.prior_weight,
    )

    logger.info(f"Training finished. Best validation Pearson: {best:.4f}")


if __name__ == "__main__":
    main()