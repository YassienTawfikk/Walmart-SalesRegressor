#!/bin/bash
#SBATCH --job-name=smart_retail_regressor_train
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mem=64G
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:1

module load python
cd ..

python scripts/training.py fit \
  --data.split_date="2012-04-13" \
  --model.max_depth=21 \
  --model.n_estimators=212 \
  --model.random_state=42 \
  --model.max_features=1.0 \
  --trainer.accelerator=gpu
