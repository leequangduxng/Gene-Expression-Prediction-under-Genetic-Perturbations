#!/bin/bash
set -e

CONFIG=${1:-configs/default.yaml}

python -m src.experiments.run_train \
  --config $CONFIG


# =========================
# File: scripts/evaluate_unseen.sh
# =========================
#!/bin/bash
set -e

CONFIG=${1:-configs/default.yaml}

python -m src.experiments.run_eval \
  --config $CONFIG