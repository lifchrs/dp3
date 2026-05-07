"""Dump a PLY for every frame the overfit run trained on (episode 8)."""
import os, sys, numpy as np, zarr

ZARR = '/home/ap977/GRILL/new_project/3D-Diffusion-Policy/3D-Diffusion-Policy/data/pick_ball_realpc_v2.zarr'
OUT  = '/home/ap977/GRILL/new_project/3D-Diffusion-Policy/data/overfit_plys'
EP_IDX = 8   # selected by seed=42 + max_train_episodes=1

os.makedirs(OUT, exist_ok=True)
zr = zarr.open(ZARR, 'r')
ends = np.asarray(zr['meta']['episode_ends'])
start = 0 if EP_IDX == 0 else int(ends[EP_IDX - 1])
end = int(ends[EP_IDX])
print(f'episode {EP_IDX}: frames {start}-{end} ({end-start} frames)')
pcs = zr['data']['point_cloud'][start:end]  # (T, 4096, 3)

def write_ply(path, pts):
    n = pts.shape[0]
    with open(path, 'w') as f:
        f.write(f'ply\nformat ascii 1.0\nelement vertex {n}\n')
        f.write('property float x\nproperty float y\nproperty float z\nend_header\n')
        for p in pts:
            f.write(f'{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n')

for t, pc in enumerate(pcs):
    write_ply(f'{OUT}/frame_{t:04d}.ply', pc)
    if (t+1) % 100 == 0:
        print(f'  {t+1}/{len(pcs)}')
print(f'Done -> {OUT}')
