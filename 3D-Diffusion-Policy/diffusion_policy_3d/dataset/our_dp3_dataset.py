"""OurDP3Dataset — extends the base point-cloud dataset with:

- state_noise_sigma: Gaussian noise added to agent_pos during training (DAGGER-lite).
- pc_noise_sigma:    Gaussian noise added to point_cloud xyz during training.
- frame_stride:      Decimate sampled sequences by this factor (effective control
                     frequency = sim_freq / frame_stride). Useful for long horizons
                     or when many frames are nearly static.

Drop-in replacement for MetaworldDataset; same expected zarr layout
(`data/state`, `data/action`, `data/point_cloud`, `meta/episode_ends`).

NOTE on `data/point_cloud` in zarr:
  This is *NOT* the same as the `point_cloud` field in the original sim_infra
  HDF5 (which is a synthetic 4.5cm-sphere on the ball that we don't use).
  The zarr's `data/point_cloud` is depth-derived: produced by
  `convert_pickball_realpc_to_zarr.py`, which reads `h5["depth"]` + camera
  intrinsics/extrinsics, unprojects to world frame, crops to a workspace
  bbox, and subsamples to n_pts random points.
"""
from __future__ import annotations
from typing import Dict, Optional
import copy
import numpy as np
import torch

from diffusion_policy_3d.common.pytorch_util import dict_apply
from diffusion_policy_3d.common.replay_buffer import ReplayBuffer
from diffusion_policy_3d.common.sampler import (
    SequenceSampler, get_val_mask, downsample_mask,
)
from diffusion_policy_3d.model.common.normalizer import LinearNormalizer
from diffusion_policy_3d.dataset.base_dataset import BaseDataset


class OurDP3Dataset(BaseDataset):
    def __init__(
        self,
        zarr_path: str,
        horizon: int = 1,
        pad_before: int = 0,
        pad_after: int = 0,
        seed: int = 42,
        val_ratio: float = 0.0,
        max_train_episodes: int | None = None,
        state_noise_sigma: float = 0.0,
        pc_noise_sigma: float = 0.0,
        frame_stride: int = 1,
    ):
        super().__init__()
        self.state_noise_sigma = float(state_noise_sigma)
        self.pc_noise_sigma = float(pc_noise_sigma)
        self.frame_stride = max(1, int(frame_stride))

        self.replay_buffer = ReplayBuffer.copy_from_path(
            zarr_path, keys=["state", "action", "point_cloud"]
        )
        val_mask = get_val_mask(
            n_episodes=self.replay_buffer.n_episodes,
            val_ratio=val_ratio,
            seed=seed,
        )
        train_mask = ~val_mask
        train_mask = downsample_mask(
            mask=train_mask, max_n=max_train_episodes, seed=seed
        )

        # With frame_stride > 1, the sampler fetches a longer span and we
        # decimate inside _sample_to_data. Pad bounds scale accordingly.
        s = self.frame_stride
        eff_seq_len = int(horizon * s)
        eff_pad_before = int(pad_before * s)
        eff_pad_after = int(pad_after * s)
        self.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=eff_seq_len,
            pad_before=eff_pad_before,
            pad_after=eff_pad_after,
            episode_mask=train_mask,
        )

        self.train_mask = train_mask
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after
        self.val_ratio = float(val_ratio)

    def get_validation_dataset(self):
        # When val_ratio == 0 (overfit configs), there are no held-out episodes.
        # Returning the inverted train mask in that case gives a "validation set"
        # that is everything-NOT-training (e.g. 99 of 100 episodes for an
        # overfit-1-episode config), turning each val pass into a multi-minute
        # OOD scan and dwarfing the actual training compute. Instead, validate
        # on the training episodes themselves — train MSE == val MSE is the
        # right invariant for overfit, and it's cheap.
        val_set = copy.copy(self)
        s = self.frame_stride
        val_episode_mask = self.train_mask if self.val_ratio == 0.0 else ~self.train_mask
        val_set.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=int(self.horizon * s),
            pad_before=int(self.pad_before * s),
            pad_after=int(self.pad_after * s),
            episode_mask=val_episode_mask,
        )
        val_set.train_mask = val_episode_mask
        return val_set

    def get_normalizer(self, mode: str = "limits", **kwargs):
        data = {
            "action": self.replay_buffer["action"],
            "agent_pos": self.replay_buffer["state"][..., :],
            "point_cloud": self.replay_buffer["point_cloud"],
        }
        normalizer = LinearNormalizer()
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        return normalizer

    def __len__(self) -> int:
        return len(self.sampler)

    def _sample_to_data(self, sample):
        s = self.frame_stride
        agent_pos = sample["state"][::s][: self.horizon].astype(np.float32)
        point_cloud = sample["point_cloud"][::s][: self.horizon].astype(np.float32)
        action = sample["action"][::s][: self.horizon].astype(np.float32)

        if self.state_noise_sigma > 0:
            agent_pos = agent_pos + np.random.randn(*agent_pos.shape).astype(
                np.float32
            ) * self.state_noise_sigma
        if self.pc_noise_sigma > 0:
            point_cloud = point_cloud + np.random.randn(*point_cloud.shape).astype(
                np.float32
            ) * self.pc_noise_sigma

        return {
            "obs": {
                "point_cloud": point_cloud,
                "agent_pos": agent_pos,
            },
            "action": action,
        }

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.sampler.sample_sequence(idx)
        data = self._sample_to_data(sample)
        return dict_apply(data, torch.from_numpy)
