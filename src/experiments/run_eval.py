"""
Evaluate a trained model checkpoint on seen/unseen perturbations.
"""
import torch
from src.utils.config import load_config
from src.models import VAE, ConditionalVAE
from src.datasets.dataloader import create_dataloader
from src.evaluation.unseen_eval import evaluate_unseen, evaluate_by_perturbation


def load_model(cfg, checkpoint_path, device):
    mcfg = cfg.model
    if mcfg.name.lower() == "vae":
        model = VAE(**mcfg.params)
    else:
        model = ConditionalVAE(**mcfg.params)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    return model


def main():
    cfg = load_config("configs/default.yaml")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    test_loader = create_dataloader(cfg.dataset, split="test")
    model = load_model(cfg, cfg.evaluation.checkpoint, device)

    metrics = evaluate_unseen(model, test_loader, device)
    print("Overall unseen metrics:")
    for k, v in metrics.items():
        if k != "per_gene_pearson":
            print(f"  {k}: {v}")

    if cfg.evaluation.get("by_perturbation", False):
        grouped = evaluate_by_perturbation(model, test_loader, device)
        print("\nPer-perturbation results:")
        for p, res in grouped.items():
            print(p, res)


if __name__ == "__main__":
    main()