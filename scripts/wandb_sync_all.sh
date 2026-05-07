#!/bin/bash
# Sync all offline wandb runs under DP3 outputs to wandb cloud.
set -uo pipefail
source /home/ap977/anaconda3/etc/profile.d/conda.sh
conda activate dp3
ROOT=/home/ap977/GRILL/new_project/3D-Diffusion-Policy/3D-Diffusion-Policy/data/outputs
for d in "$ROOT"/*/wandb/offline-run-*; do
    [[ -d "$d" ]] || continue
    echo "[wandb-sync] $(basename $d)"
    wandb sync "$d" 2>&1 | tail -3
done
