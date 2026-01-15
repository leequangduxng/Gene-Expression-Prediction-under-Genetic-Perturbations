#!/bin/bash
set -e

# End-to-end reproduction script

python scripts/preprocess_data.py \
  --input data/raw_dataset.pt \
  --output data/processed

bash scripts/train.sh configs/default.yaml
bash scripts/evaluate_unseen.sh configs/default.yaml

echo "Reproduction complete."