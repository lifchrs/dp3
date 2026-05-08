#!/bin/bash
#SBATCH --job-name=convert_pickball_wujipose
#SBATCH --partition=fang,gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/home/ap977/GRILL/new_project/3D-Diffusion-Policy/logs/convert_pickball_wujipose_%j.out
#SBATCH --error=/home/ap977/GRILL/new_project/3D-Diffusion-Policy/logs/convert_pickball_wujipose_%j.err
#SBATCH --chdir=/home/ap977/GRILL/new_project/3D-Diffusion-Policy/3D-Diffusion-Policy

set -e
source /home/ap977/anaconda3/etc/profile.d/conda.sh
conda activate dp3
python -u scripts/convert_pickball_wuji_pose_to_zarr.py \
  --src /home/ap977/GRILL/new_project/DATA/pick_ball_pick_ball \
  --out /home/ap977/GRILL/new_project/3D-Diffusion-Policy/3D-Diffusion-Policy/data/pick_ball_wujipose.zarr
