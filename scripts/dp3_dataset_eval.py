"""Feed actual dataset samples to the trained policy and compare.

If MSE is low here → bug is in my custom data prep in dp3_openloop.py.
If MSE is still high → bug is in the model itself.
"""
import argparse, sys
sys.path.insert(0, '/home/ap977/GRILL/new_project/3D-Diffusion-Policy/3D-Diffusion-Policy')
import torch, dill, hydra, numpy as np
from omegaconf import OmegaConf
from termcolor import cprint
from diffusion_policy_3d.dataset.metaworld_dataset import MetaworldDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--zarr', default='/home/ap977/GRILL/new_project/3D-Diffusion-Policy/3D-Diffusion-Policy/data/pick_ball.zarr')
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()

    payload = torch.load(open(args.ckpt, 'rb'), map_location='cpu', pickle_module=dill, weights_only=False)
    cfg = payload['cfg']
    horizon = cfg.horizon
    n_obs = cfg.n_obs_steps
    n_act = cfg.n_action_steps
    cprint(f'horizon={horizon} n_obs={n_obs} n_act={n_act}', 'cyan')

    policy = hydra.utils.instantiate(cfg.policy)
    policy.load_state_dict(payload['state_dicts']['model'], strict=False)
    if 'ema_model' in payload['state_dicts']:
        policy.load_state_dict(payload['state_dicts']['ema_model'], strict=False)
        cprint('using EMA', 'green')
    policy = policy.to(args.device).eval()

    ds = MetaworldDataset(args.zarr, horizon=horizon,
                          pad_before=n_obs - 1, pad_after=n_act - 1,
                          max_train_episodes=1, val_ratio=0.0)
    cprint(f'dataset has {len(ds)} samples', 'cyan')

    ses = list(range(0, len(ds), max(1, len(ds) // 6)))[:6]
    all_mse = []
    for idx in ses:
        sample = ds[idx]
        # sample['obs']: dict with point_cloud (T,512,3), agent_pos (T,54)
        # sample['action']: (T,54)
        obs_dict = {k: v[None].to(args.device) for k, v in sample['obs'].items()}
        gt_action_full = sample['action']  # (T, 54)  T=horizon=16
        with torch.no_grad():
            out = policy.predict_action(obs_dict)
        pred = out['action'].cpu().numpy()[0]   # (n_act, 54)
        # Same slice the policy uses internally: [n_obs-1 : n_obs-1+n_act]
        gt = gt_action_full[n_obs - 1 : n_obs - 1 + n_act].numpy()
        mse = float(((pred - gt) ** 2).mean())
        all_mse.append(mse)
        if idx == ses[0]:
            cprint(f'\n[dump] dataset_idx={idx}', 'magenta')
            cprint(f'  pred[0,:6]: {[round(float(x),4) for x in pred[0,:6]]}', 'magenta')
            cprint(f'  gt[0,:6]:   {[round(float(x),4) for x in gt[0,:6]]}', 'magenta')
            cprint(f'  per-dim L1: {np.mean(np.abs(pred[0]-gt[0])):.4f}', 'magenta')
            cprint(f'  L2 (RMSE step0): {np.sqrt(((pred[0]-gt[0])**2).mean()):.4f}', 'magenta')
        cprint(f'idx={idx:>5d}  chunk_mse={mse:.5f}', 'green' if mse < 0.01 else 'yellow')

    cprint('-'*60, 'cyan')
    cprint(f'aggregate chunk MSE: mean={np.mean(all_mse):.5f}  median={np.median(all_mse):.5f}', 'cyan')


if __name__ == '__main__':
    main()
