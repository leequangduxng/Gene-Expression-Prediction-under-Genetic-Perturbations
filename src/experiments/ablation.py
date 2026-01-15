"""
Run simple ablation studies (e.g., without gene prior, without conditioning).
Results are printed for quick comparison.
"""
import copy
import torch
from src.utils.config import load_config
from src.experiments.run_train import build_model
from src.datasets.dataloader import create_dataloader
from src.training import Trainer


def run_variant(cfg, name, modify_fn):
    cfg_v = copy.deepcopy(cfg)
    modify_fn(cfg_v)
    print(f"\n=== Running ablation: {name} ===")

    train_loader = create_dataloader(cfg_v.dataset, split="train")
    val_loader = create_dataloader(cfg_v.dataset, split="val")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = build_model(cfg_v)
    trainer = Trainer(model, device=device, lr=cfg_v.training.lr)
    best = trainer.train(
        train_loader,
        val_loader,
        num_epochs=cfg_v.training.epochs,
        kl_weight=cfg_v.training.kl_weight,
        prior_weight=cfg_v.training.prior_weight,
    )
    print(f"Best Pearson ({name}): {best:.4f}")



def main():
    cfg = load_config("configs/default.yaml")

    run_variant(cfg, "full", lambda c: None)
    run_variant(cfg, "no_gene_prior", lambda c: c.model.update({"use_gene_prior": False}))
    run_variant(cfg, "small_latent", lambda c: c.model.params.update({"latent_dim": 16}))


if __name__ == "__main__":
    main()
