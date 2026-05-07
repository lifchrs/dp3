"""Convert h2h transfer HDF5 episodes to DP3 zarr format.

State = [left_arm_qpos(7), right_arm_qpos(7), left_hand_qpos(20), right_hand_qpos(20)] = 54-D
Action = ctrl (54-D actuator commands)
Point cloud = h5['point_cloud'] (T, 512, 3) in world frame
"""
import argparse, glob, os, sys
import h5py, numpy as np, zarr
from termcolor import cprint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='/home/ap977/GRILL/new_project/DATA/hand_to_hand_transfer_transfer_object')
    ap.add_argument('--out', default='/home/ap977/GRILL/new_project/3D-Diffusion-Policy/3D-Diffusion-Policy/data/h2h_transfer.zarr')
    ap.add_argument('--name', default=None, help='task name; if set, overrides src/out as DATA/{name}/  and zarr_root/{name}.zarr')
    ap.add_argument('--max_episodes', type=int, default=None)
    args = ap.parse_args()

    fps = sorted(glob.glob(os.path.join(args.src, '*.hdf5')))
    if args.max_episodes: fps = fps[:args.max_episodes]
    cprint(f"Converting {len(fps)} episodes -> {args.out}", 'cyan')

    states, pcs, acts, ends = [], [], [], []
    total = 0
    for i, fp in enumerate(fps):
        with h5py.File(fp, 'r') as f:
            la = np.asarray(f['left_arm_qpos'])
            ra = np.asarray(f['right_arm_qpos'])
            lh = np.asarray(f['left_hand_qpos'])
            rh = np.asarray(f['right_hand_qpos'])
            state = np.concatenate([la, ra, lh, rh], axis=1).astype(np.float32)  # (T, 54)
            pc = np.asarray(f['point_cloud']).astype(np.float32)  # (T, 512, 3)
            act = np.asarray(f['ctrl']).astype(np.float32)        # (T, 54)
        T = state.shape[0]
        assert pc.shape[0] == T and act.shape[0] == T, f"size mismatch {fp}"
        states.append(state); pcs.append(pc); acts.append(act)
        total += T
        ends.append(total)
        if (i+1) % 10 == 0: cprint(f"  {i+1}/{len(fps)} episodes ({total} frames)", 'yellow')

    state_arr = np.concatenate(states, axis=0)
    pc_arr = np.concatenate(pcs, axis=0)
    act_arr = np.concatenate(acts, axis=0)
    ends_arr = np.array(ends, dtype=np.int64)

    if os.path.exists(args.out): os.system(f'rm -rf {args.out}')
    os.makedirs(args.out, exist_ok=True)
    root = zarr.group(args.out)
    data = root.create_group('data')
    meta = root.create_group('meta')
    comp = zarr.Blosc(cname='zstd', clevel=3, shuffle=1)
    data.create_dataset('state', data=state_arr, chunks=(100, 54), dtype='float32', compressor=comp, overwrite=True)
    data.create_dataset('action', data=act_arr, chunks=(100, 54), dtype='float32', compressor=comp, overwrite=True)
    data.create_dataset('point_cloud', data=pc_arr, chunks=(100, 512, 3), dtype='float32', compressor=comp, overwrite=True)
    meta.create_dataset('episode_ends', data=ends_arr, dtype='int64', compressor=comp, overwrite=True)

    cprint('-'*50, 'cyan')
    cprint(f'state shape:       {state_arr.shape}  range [{state_arr.min():.3f}, {state_arr.max():.3f}]', 'green')
    cprint(f'action shape:      {act_arr.shape}  range [{act_arr.min():.3f}, {act_arr.max():.3f}]', 'green')
    cprint(f'point_cloud shape: {pc_arr.shape}  range [{pc_arr.min():.3f}, {pc_arr.max():.3f}]', 'green')
    cprint(f'episode_ends:      {ends_arr.shape} ({len(ends_arr)} episodes)', 'green')
    cprint(f'Saved zarr to {args.out}', 'green')

if __name__ == '__main__':
    main()
