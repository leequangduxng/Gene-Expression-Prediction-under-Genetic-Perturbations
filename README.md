# Gene Expression Prediction under Genetic Perturbations

This repository contains a research-oriented deep learning framework for **predicting gene expression responses under genetic perturbations**, with a strong focus on **generalization across cell types and unseen perturbations**.

## 🔬 Project Overview

Genetic perturbation experiments (e.g. gene knock-out / knock-down) are expensive and limited in coverage.  
This project aims to **learn a generative model of gene expression** that can accurately predict responses to **unseen genetic perturbations**, leveraging:

- Deep generative models (VAE / Conditional VAE)
- Biological priors and gene regulatory knowledge
- Cross-cell and out-of-distribution generalization

### Key Results
- Improved generalization over baseline models
- **+5–8% Pearson correlation** on unseen perturbations

---

## 🧠 Method Highlights

- **Input**: Gene expression profiles + perturbation identifiers
- **Model**: Deep generative model with perturbation conditioning
- **Biological priors**:
  - Gene regulatory network–aware regularization
  - Structured latent representations
- **Evaluation**:
  - Seen vs unseen perturbations
  - Pearson correlation, MSE, R²

---

## 📁 Repository Structure (High-level)

src/
├── datasets/ # data loading & preprocessing
├── models/ # generative models + biological priors
├── training/ # training loops and losses
├── evaluation/ # metrics and unseen generalization
├── experiments/ # runnable scripts

## ⚙️ Installation

### Option 1: pip
```bash
pip install -r requirements.txt

### Option 2: conda
```bash
conda env create -f environment.yml
conda activate gene-perturb

### 🚀 Usage

# Preprocess data
python scripts/preprocess_data.py

# Train model
python src/experiments/run_train.py --config configs/default.yaml

# Evaluate unseen perturbations
bash scripts/evaluate_unseen.sh

