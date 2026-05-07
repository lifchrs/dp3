"""Convert pick_ball HDF5 to DP3 zarr using REAL sim depth → world-frame point clouds.

NOTE on naming:
  - The HDF5 has both `h5["depth"]` (raw scene_cam depth) and `h5["point_cloud"]`
    (sim_infra's synthetic 4.5cm-sphere on the ball). We DO NOT use h5["point_cloud"];
    we ONLY use h5["depth"] + intrinsic/extrinsic and unproject ourselves.
  - The zarr key `data/point_cloud` is depth-derived (workspace-cropped, 4096 pts).
    Same name as DP3 dataset expects, but the contents are computed from depth.

Per-frame:
  - read depth (H, W), intrinsic K (3,3), extrinsic E (4,4) cam-to-world (OpenGL conv)
  - unproject every valid pixel to camera frame, transform to world
  - workspace-crop + random-subsample to n_pts (default 4096)

Action = h5["ctrl"] (54-D, MuJoCo natural ordering [larm, lhand, rarm, rhand])
State  = [larm(7), lhand(20), rarm(7), rhand(20)] from per-side qpos arrays
"""
import argparse, glob, os
import h5py, numpy as np, zarr
from termcolor import cprint


WS_BBOX = np.array([[-0.2, 0.8],   # x  (front-back of workspace, world frame)
                     [-0.6, 0.6],   # y  (left-right)
                     [0.66, 1.20]], # z  (above table top to filter table out; ball+bin still visible)
                    dtype=np.float32)


def depth_to_pc_world(depth, K, E, n_pts=4096, max_depth=4.0, ws=WS_BBOX, rng=None):
    """Unproject depth, crop to workspace bbox in world frame, random subsample."""
    H, W = depth.shape
    fx, fy = K[0, 0], K[1, 1]; cx, cy = K[0, 2], K[1, 2]
    valid = (depth > 1e-3) & (depth < max_depth) & np.isfinite(depth)
    if not np.any(valid):
        return np.zeros((n_pts, 3), dtype=np.float32)
    u = np.arange(W, dtype=np.float32); v = np.arange(H, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    z = depth[valid]; xp = uu[valid]; yp = vv[valid]
    x_cam = (xp - cx) * z / fx
    y_cam = -(yp - cy) * z / fy
    z_cam = -z
    pts_cam = np.stack([x_cam, y_cam, z_cam], axis=1)
    R = E[:3, :3]; t = E[:3, 3]
    pts_world = pts_cam @ R.T + t
    # Crop to workspace bbox (drops ~80%+ irrelevant background)
    in_ws = ((pts_world[:, 0] >= ws[0, 0]) & (pts_world[:, 0] <= ws[0, 1]) &
             (pts_world[:, 1] >= ws[1, 0]) & (pts_world[:, 1] <= ws[1, 1]) &
             (pts_world[:, 2] >= ws[2, 0]) & (pts_world[:, 2] <= ws[2, 1]))
    pts_world = pts_world[in_ws]
    n = pts_world.shape[0]
    rng = rng or np.random
    if n == 0:
        return np.zeros((n_pts, 3), dtype=np.float32)
    if n >= n_pts: idx = rng.choice(n, n_pts, replace=False)
    else: idx = rng.choice(n, n_pts, replace=True)
    return pts_world[idx].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='/home/ap977/GRILL/new_project/DATA/pick_ball_pick_ball')
    ap.add_argument('--out', default='/home/ap977/GRILL/new_project/3D-Diffusion-Policy/3D-Diffusion-Policy/data/pick_ball_realpc.zarr')
    ap.add_argument('--n_pts', type=int, default=4096)
    args = ap.parse_args()

    fps = sorted(glob.glob(os.path.join(args.src, '*.hdf5')))
    cprint(f'Converting {len(fps)} episodes -> {args.out}', 'cyan')

    rng = np.random.RandomState(42)
    states, pcs, acts, ends = [], [], [], []
    total = 0
    for i, fp in enumerate(fps):
        with h5py.File(fp, 'r') as f:
            la = np.asarray(f['left_arm_qpos']); ra = np.asarray(f['right_arm_qpos'])
            lh = np.asarray(f['left_hand_qpos']); rh = np.asarray(f['right_hand_qpos'])
            # MuJoCo actuator/qpos layout: [larm(7), lhand(20), rarm(7), rhand(20)]
            state = np.concatenate([la, lh, ra, rh], axis=1).astype(np.float32)
            ctrl = np.asarray(f['ctrl']).astype(np.float32)
            depths = np.asarray(f['depth'])  # (T, H, W)
            K = np.asarray(f['camera']['intrinsic_matrix'])
            E = np.asarray(f['camera']['extrinsic_matrix'])
            if K.ndim == 3: K = K[0]
            if E.ndim == 3: E = E[0]
        T = state.shape[0]
        pcs_ep = np.zeros((T, args.n_pts, 3), dtype=np.float32)
        for t in range(T):
            pcs_ep[t] = depth_to_pc_world(depths[t], K, E, n_pts=args.n_pts, rng=rng)
        states.append(state); pcs.append(pcs_ep); acts.append(ctrl)
        total += T
        ends.append(total)
        if (i + 1) % 5 == 0: cprint(f'  {i+1}/{len(fps)}  ({total} frames)', 'yellow')

    state_arr = np.concatenate(states); pc_arr = np.concatenate(pcs)
    act_arr = np.concatenate(acts); ends_arr = np.array(ends, dtype=np.int64)
    if os.path.exists(args.out): os.system(f'rm -rf {args.out}')
    os.makedirs(args.out, exist_ok=True)
    root = zarr.group(args.out)
    data = root.create_group('data'); meta = root.create_group('meta')
    comp = zarr.Blosc(cname='zstd', clevel=3, shuffle=1)
    data.create_dataset('state', data=state_arr, chunks=(100, 54), compressor=comp, overwrite=True)
    data.create_dataset('action', data=act_arr, chunks=(100, 54), compressor=comp, overwrite=True)
    data.create_dataset('point_cloud', data=pc_arr, chunks=(100, args.n_pts, 3), compressor=comp, overwrite=True)
    meta.create_dataset('episode_ends', data=ends_arr, compressor=comp, overwrite=True)
    cprint('-' * 50, 'cyan')
    cprint(f'state {state_arr.shape}  action {act_arr.shape}  pc {pc_arr.shape}', 'green')
    cprint(f'pc xyz range: x=[{pc_arr[:,:,0].min():.2f},{pc_arr[:,:,0].max():.2f}] y=[{pc_arr[:,:,1].min():.2f},{pc_arr[:,:,1].max():.2f}] z=[{pc_arr[:,:,2].min():.2f},{pc_arr[:,:,2].max():.2f}]', 'green')
    cprint(f'episodes {ends_arr.shape[0]}', 'green')

if __name__ == '__main__':
    main()
