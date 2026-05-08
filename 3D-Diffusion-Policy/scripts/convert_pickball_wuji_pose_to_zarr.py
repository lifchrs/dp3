"""Convert HDF5 to DP3 zarr with `wuji_pose` 52-D action layout.

Action per frame (52-D, bimanual):
  [L_mocap_pos(3), L_mocap_rotvec(3), L_hand_ctrl(20),
   R_mocap_pos(3), R_mocap_rotvec(3), R_hand_ctrl(20)]

Read from HDF5:
  - h5["mocap_pos_{side}"][t]                        : 3-D wrist target pos (world)
  - h5["mocap_quat_{side}"][t]                       : wxyz quaternion -> rotvec via scipy
  - h5["ctrl"][t, 7:27]  (left)  / [t, 34:54] (right): 20-D commanded hand actuator targets

State (54-D, unchanged from convert_pickball_realpc_to_zarr.py):
  [larm(7), lhand(20), rarm(7), rhand(20)] from per-side qpos arrays.

PC (depth-derived, scene_cam, workspace-cropped, 4096 pts).
"""
import argparse, glob, os
import h5py, numpy as np, zarr
from scipy.spatial.transform import Rotation as R
from termcolor import cprint


WS_BBOX = np.array([[-0.2, 0.8],
                    [-0.6, 0.6],
                    [0.66, 1.20]],
                   dtype=np.float32)


def depth_to_pc_world(depth, K, E, n_pts=4096, max_depth=4.0, ws=WS_BBOX, rng=None):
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
    Rm = E[:3, :3]; t = E[:3, 3]
    pts_world = pts_cam @ Rm.T + t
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


def quat_wxyz_to_rotvec(q_wxyz):
    """(T, 4) wxyz -> (T, 3) axis-angle rotvec."""
    q_xyzw = q_wxyz[:, [1, 2, 3, 0]]
    return R.from_quat(q_xyzw).as_rotvec().astype(np.float32)


def build_action_wuji_pose(f):
    """Build 52-D wuji_pose action from h5: [Lpos, Lrotvec, Lhand, Rpos, Rrotvec, Rhand]."""
    Lp = np.asarray(f['mocap_pos_left'], dtype=np.float32)            # (T, 3)
    Rp = np.asarray(f['mocap_pos_right'], dtype=np.float32)           # (T, 3)
    Lr = quat_wxyz_to_rotvec(np.asarray(f['mocap_quat_left']))        # (T, 3)
    Rr = quat_wxyz_to_rotvec(np.asarray(f['mocap_quat_right']))       # (T, 3)
    ctrl = np.asarray(f['ctrl'], dtype=np.float32)
    Lh = ctrl[:, 7:27]
    Rh = ctrl[:, 34:54]
    act = np.concatenate([Lp, Lr, Lh, Rp, Rr, Rh], axis=1).astype(np.float32)
    assert act.shape[1] == 52, f"action dim {act.shape[1]} != 52"
    return act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='/home/ap977/GRILL/new_project/DATA/pick_ball_pick_ball')
    ap.add_argument('--out', default='/home/ap977/GRILL/new_project/3D-Diffusion-Policy/3D-Diffusion-Policy/data/pick_ball_wujipose.zarr')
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
            state = np.concatenate([la, lh, ra, rh], axis=1).astype(np.float32)
            action = build_action_wuji_pose(f)
            depths = np.asarray(f['depth'])
            K = np.asarray(f['camera']['intrinsic_matrix'])
            E = np.asarray(f['camera']['extrinsic_matrix'])
            if K.ndim == 3: K = K[0]
            if E.ndim == 3: E = E[0]
        T = state.shape[0]
        pcs_ep = np.zeros((T, args.n_pts, 3), dtype=np.float32)
        for t in range(T):
            pcs_ep[t] = depth_to_pc_world(depths[t], K, E, n_pts=args.n_pts, rng=rng)
        states.append(state); pcs.append(pcs_ep); acts.append(action)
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
    data.create_dataset('action', data=act_arr, chunks=(100, 52), compressor=comp, overwrite=True)
    data.create_dataset('point_cloud', data=pc_arr, chunks=(100, args.n_pts, 3), compressor=comp, overwrite=True)
    meta.create_dataset('episode_ends', data=ends_arr, compressor=comp, overwrite=True)
    cprint('-' * 50, 'cyan')
    cprint(f'state {state_arr.shape}  action {act_arr.shape} (52-D wuji_pose)  pc {pc_arr.shape}', 'green')
    cprint(f'pc xyz range: x=[{pc_arr[:,:,0].min():.2f},{pc_arr[:,:,0].max():.2f}] y=[{pc_arr[:,:,1].min():.2f},{pc_arr[:,:,1].max():.2f}] z=[{pc_arr[:,:,2].min():.2f},{pc_arr[:,:,2].max():.2f}]', 'green')
    cprint(f'action layout: [Lpos(3) Lrot(3) Lhand(20) Rpos(3) Rrot(3) Rhand(20)]', 'green')
    cprint(f'  Lpos range:    [{act_arr[:,0:3].min():.3f}, {act_arr[:,0:3].max():.3f}]', 'green')
    cprint(f'  Lrot range:    [{act_arr[:,3:6].min():.3f}, {act_arr[:,3:6].max():.3f}]', 'green')
    cprint(f'  Lhand range:   [{act_arr[:,6:26].min():.3f}, {act_arr[:,6:26].max():.3f}]', 'green')
    cprint(f'episodes {ends_arr.shape[0]}', 'green')


if __name__ == '__main__':
    main()
