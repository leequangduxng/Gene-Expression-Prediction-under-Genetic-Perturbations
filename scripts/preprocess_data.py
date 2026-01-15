"""
Preprocess raw gene expression data into train/val/test splits.
Handles normalization, log1p, and saving metadata for perturbations.
"""
import argparse
import numpy as np
import torch
from pathlib import Path

from src.datasets.preprocessing import normalize_log1p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True, help="Raw .npz or .pt data file")
    parser.add_argument("--output", type=str, required=True, help="Output directory")
    args = parser.parse_args()

    data = torch.load(args.input)
    X, y, perturb = data["X"], data["y"], data["perturbation"]

    X = normalize_log1p(X)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    torch.save({"X": X, "y": y, "perturbation": perturb}, out / "processed.pt")
    print("Preprocessing finished. Saved to", out)


if __name__ == "__main__":
    main()
