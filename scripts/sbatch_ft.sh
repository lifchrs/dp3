#!/bin/bash
#SBATCH --job-name=ft
#SBATCH --partition=fang,gpu
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=/home/ap977/GRILL/new_project/3D-Diffusion-Policy/logs/ft_%j.out
#SBATCH --error=/home/ap977/GRILL/new_project/3D-Diffusion-Policy/logs/ft_%j.err
#SBATCH --chdir=/home/ap977/GRILL/new_project/3D-Diffusion-Policy/3D-Diffusion-Policy

set -e
source /home/ap977/anaconda3/etc/profile.d/conda.sh
conda activate dp3
export PYTHONPATH=/home/ap977/GRILL/new_project/3D-Diffusion-Policy/3D-Diffusion-Policy:$PYTHONPATH
export HYDRA_FULL_ERROR=1
export WANDB_API_KEY="${WANDB_API_KEY:-}"

ALG=${ALG:-dp3}
TASK=${TASK:-pick_ball}
INFO=${INFO:-v1}
SEED=${SEED:-42}
EXP=${TASK}-${ALG}-${INFO}
RUN_DIR=/home/ap977/GRILL/new_project/3D-Diffusion-Policy/3D-Diffusion-Policy/data/outputs/${EXP}_seed${SEED}

python train.py --config-name=${ALG}.yaml \
    task=${TASK} \
    hydra.run.dir=${RUN_DIR} \
    training.debug=False \
    training.seed=${SEED} \
    training.device="cuda:0" \
    exp_name=${EXP} \
    logging.mode=online \
    logging.name=${EXP}_seed${SEED} \
    checkpoint.save_ckpt=True \
    training.num_epochs=${NUM_EPOCHS:-200} \
    training.rollout_every=20 \
    training.checkpoint_every=20 \
    checkpoint.topk.k=999
