"""Visualize point clouds from a sample pick_ball frame:

  PLY 1 — current DP3 input: workspace-cropped + 4096-pt random subsample
  PLY 2 — RANSAC plane-removed: VITRA3D-style table removal then workspace crop

All in world frame for direct visual comparison.
"""
import argparse, os, sys
import h5py, numpy as np

sys.path.insert(0, '/home/ap977/GRILL/new_project/3D-Diffusion-Policy/3D-Diffusion-Policy/scripts')
sys.path.insert(0, '/home/ap977/GRILL/new_project/VITRA3D')
from convert_pickball_realpc_to_zarr import depth_to_pc_world, WS_BBOX
from vitra.utils.ransac_plane import ransac_plane_removal


def write_ply(path, pts, rgb=None):
    n = pts.shape[0]
    if rgb is None:
        rgb = np.full_like(pts, 200, dtype=np.uint8)
    with open(path, 'w') as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p, c in zip(pts, rgb):
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {int(c[0])} {int(c[1])} {int(c[2])}\n")
    print(f"wrote {n} pts → {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hdf5', default='/home/ap977/GRILL/new_project/DATA/pick_ball_pick_ball/episode_0008_20260504_202341.hdf5')
    ap.add_argument('--frame', type=int, default=0)
    ap.add_argument('--out_dir', default='/home/ap977/GRILL/new_project/3D-Diffusion-Policy/data/pc_vis')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with h5py.File(args.hdf5, 'r') as f:
        depth = np.asarray(f['depth_head_cam'][args.frame])
        K = np.asarray(f['camera_head_cam']['intrinsic_matrix'])
        E = np.asarray(f['camera_head_cam']['extrinsic_matrix'])
        obj = np.asarray(f['task_obj_pos'][args.frame])
        bin_ = np.asarray(f['task_bin_pos'][args.frame])

    # ---- Method 1: DP3-input PC (cropped + 4096) ----
    pc_dp3 = depth_to_pc_world(depth, K, E, n_pts=4096, rng=np.random.RandomState(0))
    write_ply(os.path.join(args.out_dir, 'pc_dp3_input.ply'), pc_dp3)

    # ---- Method 2: RANSAC plane removal then workspace crop ----
    plane_mask = ransac_plane_removal(
        depth=depth, intrinsics=K,
        distance_threshold=0.02,
        min_inlier_ratio=0.10,
        min_plane_points=5000,
        max_planes=3,
    )
    # Replace plane-inlier depths with NaN; unproject the rest
    depth_no_planes = depth.copy()
    depth_no_planes[plane_mask] = np.nan
    pc_no_planes = depth_to_pc_world(depth_no_planes, K, E, n_pts=4096, rng=np.random.RandomState(0))
    write_ply(os.path.join(args.out_dir, 'pc_ransac_removed.ply'), pc_no_planes)

    print(f'\n[summary]')
    print(f'  full depth valid pixels: {int(np.sum(np.isfinite(depth) & (depth > 0)))}')
    print(f'  plane-mask size:         {int(plane_mask.sum())} ({100*plane_mask.sum()/depth.size:.1f}%)')
    print(f'  obj_pos: {obj.round(3)}  bin_pos: {bin_.round(3)}')
    # near-object count for both
    from scipy.spatial import cKDTree
    for name, pc in [('DP3 input', pc_dp3), ('RANSAC removed', pc_no_planes)]:
        tree = cKDTree(pc)
        no = len(tree.query_ball_point(obj, 0.05))
        nb = len(tree.query_ball_point(bin_, 0.06))
        print(f'  {name}: {no} pts within 5cm of object, {nb} pts within 6cm of bin')


if __name__ == '__main__':
    main()
