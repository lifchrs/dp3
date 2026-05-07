"""Open-loop sanity check for DP3 trained on pick_ball.

For each episode in --src, slide through timesteps; at each chunk start t:
  - Build obs from HDF5: point_cloud (T_obs, 512, 3), agent_pos (T_obs, 54)
  - Predict action chunk via DP3 -> (n_action_steps, 54)
  - Compare to recorded h5['ctrl'][t : t + n_action_steps]

Reports per-episode and aggregate MSE. Prints sample prediction vs gt.
"""
import argparse, glob, os, sys
sys.path.insert(0, '/home/ap977/GRILL/new_project/3D-Diffusion-Policy/3D-Diffusion-Policy')
import h5py, numpy as np, torch
import dill, hydra
from omegaconf import OmegaConf
from termcolor import cprint


def load_policy(ckpt_path: str, device='cuda:0'):
    payload = torch.load(open(ckpt_path, 'rb'), map_location='cpu', pickle_module=dill, weights_only=False)
    cfg = payload['cfg']
    policy = hydra.utils.instantiate(cfg.policy)
    # CRITICAL: must use strict=True so we KNOW if normalizer params are missing
    sd = payload['state_dicts']['model']
    missing, unexpected = policy.load_state_dict(sd, strict=False)
    cprint(f'[load] model: missing={len(missing)} unexpected={len(unexpected)}', 'magenta')
    if missing: cprint(f'  missing[:5]: {missing[:5]}', 'magenta')
    norm_in_ckpt = [k for k in sd.keys() if 'normalizer' in k.lower()]
    cprint(f'[load] normalizer keys in ckpt: {len(norm_in_ckpt)}', 'magenta')
    for k in norm_in_ckpt[:6]:
        v = sd[k]
        if hasattr(v, 'shape'): cprint(f'    {k}: {tuple(v.shape)} mean={v.float().mean():.4f} std={v.float().std():.4f}', 'magenta')
    if 'ema_model' in payload['state_dicts']:
        ema_sd = payload['state_dicts']['ema_model']
        policy.load_state_dict(ema_sd, strict=False)
        cprint('[loaded] EMA weights', 'green')
    # Verify policy's actual normalizer state after load
    if hasattr(policy, 'normalizer'):
        try:
            sd_after = policy.normalizer.state_dict()
            cprint(f'[load] policy.normalizer.state_dict keys: {list(sd_after.keys())[:6]}', 'cyan')
            for k, v in list(sd_after.items())[:6]:
                if hasattr(v,'shape'): cprint(f'    {k}: {tuple(v.shape)} mean={v.float().mean():.4f}', 'cyan')
        except Exception as e:
            cprint(f'[load] could not introspect normalizer: {e}', 'red')
    policy = policy.to(device).eval()
    n_obs = cfg.n_obs_steps
    n_act = cfg.n_action_steps
    horizon = cfg.horizon
    cprint(f'[loaded] horizon={horizon} n_obs_steps={n_obs} n_action_steps={n_act}', 'green')
    return policy, n_obs, n_act, horizon, cfg


def build_state(f):
    return np.concatenate([
        np.asarray(f['left_arm_qpos']),
        np.asarray(f['right_arm_qpos']),
        np.asarray(f['left_hand_qpos']),
        np.asarray(f['right_hand_qpos']),
    ], axis=1).astype(np.float32)


def predict_chunk(policy, pc, state, n_obs, device='cuda:0'):
    """pc: (n_obs, 512, 3), state: (n_obs, 54). Returns action chunk (T, 54)."""
    obs = {
        'point_cloud': torch.from_numpy(pc[None]).to(device),  # (1, n_obs, 512, 3)
        'agent_pos':   torch.from_numpy(state[None]).to(device),
    }
    with torch.no_grad():
        out = policy.predict_action(obs)
    return out['action'].cpu().numpy()[0]  # (n_action_steps, 54)


def sanity_dump(pred, gt, ep, t0):
    """Print pred[0] vs gt[0] for first 6 dims so we can eyeball whether model is producing reasonable values."""
    cprint(f'\n[dump] {ep} t0={t0}', 'magenta')
    cprint(f'  gt[0,:6]:   {[round(float(x),4) for x in gt[0,:6]]}', 'magenta')
    cprint(f'  pred[0,:6]: {[round(float(x),4) for x in pred[0,:6]]}', 'magenta')
    cprint(f'  gt[0,7:13]:   {[round(float(x),4) for x in gt[0,7:13]]}  (right_arm)', 'magenta')
    cprint(f'  pred[0,7:13]: {[round(float(x),4) for x in pred[0,7:13]]}', 'magenta')
    cprint(f'  per-dim L1 abs(pred-gt) chunk-step0: mean={np.mean(np.abs(pred[0]-gt[0])):.4f}', 'magenta')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--src', default='/home/ap977/GRILL/new_project/DATA/pick_ball_pick_ball')
    ap.add_argument('--max_eps', type=int, default=5)
    ap.add_argument('--max_starts', type=int, default=5, help='chunk-starts sampled per episode')
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()

    policy, n_obs, n_act, _, _ = load_policy(args.ckpt, args.device)

    fps = sorted(glob.glob(os.path.join(args.src, '*.hdf5')))[:args.max_eps]
    all_mse = []
    all_first_mse = []
    cprint(f'\n{"ep":40s} {"start":>6} {"mse_chunk":>10} {"mse_step0":>10}', 'cyan')
    for fp in fps:
        with h5py.File(fp, 'r') as f:
            pc = np.asarray(f['point_cloud']).astype(np.float32)  # (T, 512, 3)
            state = build_state(f)
            ctrl = np.asarray(f['ctrl']).astype(np.float32)
        T = pc.shape[0]
        # sample evenly through the episode
        starts = np.linspace(n_obs - 1, T - n_act - 1, args.max_starts).astype(int)
        for t0 in starts:
            obs_pc = pc[t0 - n_obs + 1 : t0 + 1]    # (n_obs, 512, 3)
            obs_st = state[t0 - n_obs + 1 : t0 + 1]
            pred = predict_chunk(policy, obs_pc, obs_st, n_obs, args.device)
            gt = ctrl[t0 : t0 + n_act]
            mse_chunk = float(((pred - gt) ** 2).mean())
            mse_step0 = float(((pred[0] - gt[0]) ** 2).mean())
            all_mse.append(mse_chunk)
            all_first_mse.append(mse_step0)
            cprint(f'{os.path.basename(fp):40s} {t0:>6} {mse_chunk:>10.5f} {mse_step0:>10.5f}',
                   'yellow' if mse_chunk > 0.01 else 'green')
            if t0 == starts[0]:  # dump first chunk per episode
                sanity_dump(pred, gt, os.path.basename(fp), t0)

    cprint('-'*70, 'cyan')
    cprint(f'aggregate: chunk MSE  mean={np.mean(all_mse):.5f}  median={np.median(all_mse):.5f}', 'cyan')
    cprint(f'aggregate: step-0 MSE mean={np.mean(all_first_mse):.5f}  median={np.median(all_first_mse):.5f}', 'cyan')


if __name__ == '__main__':
    main()
