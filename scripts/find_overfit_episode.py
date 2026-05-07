"""Identify which episode the overfit dataset selected."""
import sys
sys.path.insert(0, '/home/ap977/GRILL/new_project/3D-Diffusion-Policy/3D-Diffusion-Policy')
import numpy as np
import zarr
from diffusion_policy_3d.common.sampler import get_val_mask, downsample_mask

zarr_root = zarr.open('/home/ap977/GRILL/new_project/3D-Diffusion-Policy/3D-Diffusion-Policy/data/pick_ball.zarr', mode='r')
ends = np.asarray(zarr_root['meta']['episode_ends'])
n_episodes = len(ends)
print(f'n_episodes: {n_episodes}')
val_mask = get_val_mask(n_episodes=n_episodes, val_ratio=0.0, seed=42)
train_mask = ~val_mask
train_mask = downsample_mask(mask=train_mask, max_n=1, seed=42)
selected = np.where(train_mask)[0]
print(f'selected episode index: {selected}')
ep_idx = int(selected[0])
start = 0 if ep_idx == 0 else int(ends[ep_idx - 1])
end = int(ends[ep_idx])
print(f'episode {ep_idx}: frames {start}-{end} ({end-start} frames)')

# Now find which hdf5 this corresponds to (sorted-by-name order, same as converter)
import glob, os
fps = sorted(glob.glob('/home/ap977/GRILL/new_project/DATA/pick_ball_pick_ball/*.hdf5'))
fp = fps[ep_idx]
print(f'hdf5 file: {os.path.basename(fp)}')
