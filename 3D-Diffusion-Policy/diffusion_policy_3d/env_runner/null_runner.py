"""No-op runner — used when training without closed-loop eval. Just returns empty log."""
from typing import Dict
from diffusion_policy_3d.policy.base_policy import BasePolicy
from diffusion_policy_3d.env_runner.base_runner import BaseRunner


class NullRunner(BaseRunner):
    def __init__(self, output_dir, **kwargs):
        super().__init__(output_dir)
        self._call_count = 0

    def run(self, policy: BasePolicy) -> Dict:
        # Return an ascending score so topk_manager (mode=max) saves a new
        # checkpoint every call. Without this, only epoch=0 ckpt is kept.
        self._call_count += 1
        return {'test_mean_score': float(self._call_count)}
