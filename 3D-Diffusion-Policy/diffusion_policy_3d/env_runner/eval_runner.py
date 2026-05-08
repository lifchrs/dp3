"""EvalRunner — runs closed-loop sim eval at every checkpoint.

Strategy:
  1. Save the live `policy` (model + EMA + cfg + normalizer) to a temp ckpt
     in the format closed_loop_dp3.py expects.
  2. Spawn a subprocess in `eval_env_python` (typically `dp3_eval` with EGL +
     mujoco for fast rendering) that runs closed_loop_dp3.py against the
     temp ckpt + the configured episode.
  3. Parse the closed-loop log for [FINAL] ball_in_bin and final ball_xyz.
     Compute task_object→bin distance.
  4. Return {test_mean_score, eval_success, eval_obj_to_bin_cm} +
     (if wandb is loadable) a wandb.Video for the rendered mp4.

Configurable per-task via the env_runner section. Multiple --eval_episodes
can be specified (run sequentially); we average success.
"""
from __future__ import annotations  # makes "str | None" etc. lazy under py3.8

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List

import dill
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from termcolor import cprint

from diffusion_policy_3d.env_runner.base_runner import BaseRunner
from diffusion_policy_3d.policy.base_policy import BasePolicy

DEFAULT_EVAL_PYTHON = "/home/ap977/anaconda3/envs/vitra/bin/python"
DEFAULT_CLOSED_LOOP = "/home/ap977/GRILL/new_project/VITRA3D/evaluation/closed_loop_dp3.py"


class EvalRunner(BaseRunner):
    def __init__(
        self,
        output_dir: str | None,
        # Episode list. Each item: {"hdf5": ..., "xml": ..., "name": ...}.
        eval_episodes: List[dict] | None = None,
        # If only one episode is needed, can specify directly:
        eval_hdf5: str | None = None,
        eval_xml: str | None = None,
        # Closed-loop knobs (passed to closed_loop_dp3.py)
        steps: int = 800,
        n_pts: int = 4096,
        train_stride: int = 1,
        chunk_size: int | None = None,
        physics_substeps: int = 10,
        legacy_state_layout: bool = False,
        use_head_cam: bool = False,
        action_space: str = "ctrl",
        # Subprocess env
        eval_env_python: str = DEFAULT_EVAL_PYTHON,
        closed_loop_script: str = DEFAULT_CLOSED_LOOP,
        mujoco_gl: str = "egl",
        # If True, log mp4 as wandb video.
        log_video: bool = True,
        # Internal: pass full cfg so we can save it next to the temp ckpt
        cfg: DictConfig | dict | None = None,
    ):
        super().__init__(output_dir or "/tmp/eval_runner")
        self.cfg = cfg
        self.steps = int(steps)
        self.n_pts = int(n_pts)
        self.train_stride = int(train_stride)
        self.chunk_size = chunk_size
        self.physics_substeps = int(physics_substeps)
        self.legacy_state_layout = bool(legacy_state_layout)
        self.use_head_cam = bool(use_head_cam)
        self.action_space = str(action_space)
        self.eval_env_python = str(eval_env_python)
        self.closed_loop_script = str(closed_loop_script)
        self.mujoco_gl = str(mujoco_gl)
        self.log_video = bool(log_video)

        # Normalize episode list
        eps: List[dict] = []
        if eval_episodes:
            for ep in eval_episodes:
                eps.append({
                    "hdf5": str(ep["hdf5"]),
                    "xml": str(ep.get("xml") or ep["hdf5"].replace(".hdf5", ".xml")),
                    "name": str(ep.get("name") or Path(ep["hdf5"]).stem),
                })
        elif eval_hdf5:
            xml = eval_xml or eval_hdf5.replace(".hdf5", ".xml")
            eps.append({"hdf5": str(eval_hdf5), "xml": str(xml), "name": Path(eval_hdf5).stem})
        if not eps:
            cprint("[EvalRunner] WARNING: no eval episodes configured; skipping", "yellow")
        self.eval_episodes = eps

        os.makedirs(self.output_dir, exist_ok=True)
        self._call_count = 0  # for unique tmp ckpt names

    # ---------------------------------------------------------------- helpers

    def _load_cfg(self) -> DictConfig:
        if self.cfg is not None:
            return OmegaConf.create(
                OmegaConf.to_container(self.cfg, resolve=True)
                if isinstance(self.cfg, DictConfig)
                else self.cfg
            )
        # Fallback: read hydra-saved cfg from <run_dir>/.hydra/config.yaml
        # We assume output_dir is .../checkpoints/eval, so two levels up.
        for candidate in [
            Path(self.output_dir) / ".hydra" / "config.yaml",
            Path(self.output_dir).parent / ".hydra" / "config.yaml",
            Path(self.output_dir).parent.parent / ".hydra" / "config.yaml",
        ]:
            if candidate.exists():
                return OmegaConf.load(candidate)
        raise RuntimeError(
            "EvalRunner could not locate cfg. Pass cfg via __init__ or run from a hydra run dir."
        )

    def _save_temp_ckpt(self, policy: BasePolicy) -> str:
        """Save model state + minimal cfg in the layout closed_loop_dp3.py expects.

        Only `cfg.policy` and the three horizon/obs/action ints are needed at
        load time. We resolve those eagerly and drop everything else (multi_run,
        hydra, etc.) so the temp ckpt is portable across hydra contexts.
        """
        full_cfg = self._load_cfg()
        # Resolve just the bits we need; build a slim cfg dict
        slim = {
            "policy": OmegaConf.to_container(full_cfg.policy, resolve=True),
            "horizon": int(full_cfg.horizon) if "horizon" in full_cfg else 16,
            "n_obs_steps": int(full_cfg.n_obs_steps) if "n_obs_steps" in full_cfg else 2,
            "n_action_steps": int(full_cfg.n_action_steps) if "n_action_steps" in full_cfg else 8,
        }
        cfg_slim = OmegaConf.create(slim)
        payload = {
            "cfg": cfg_slim,
            "state_dicts": {"model": policy.state_dict()},
        }
        ckpt_path = Path(self.output_dir) / "eval_runner_tmp.ckpt"
        torch.save(payload, ckpt_path, pickle_module=dill)
        return str(ckpt_path)

    def _run_closed_loop(self, ckpt_path: str, ep: dict, log_path: str, mp4_path: str) -> int:
        """Run a closed-loop eval as its own sbatch job and wait for it to finish.

        This dispatches each eval to a separate GPU node so all 10 can run in
        true parallel — no GPU mem contention with the training process.
        """
        # Build the inner shell command that the sbatch job will run.
        py_args = [
            "-u", self.closed_loop_script,
            "--ckpt", ckpt_path,
            "--xml_from_hdf5", ep["xml"],
            "--init_from_hdf5", ep["hdf5"],
            "--match_camera_hdf5", ep["hdf5"],
            "--steps", str(self.steps),
            "--n_pts", str(self.n_pts),
            "--train_stride", str(self.train_stride),
            "--physics_substeps", str(self.physics_substeps),
            "--out", mp4_path,
            "--log_every", "100",
        ]
        if self.chunk_size is not None:
            py_args += ["--chunk_size", str(self.chunk_size)]
        if self.legacy_state_layout:
            py_args += ["--legacy_state_layout"]
        if self.use_head_cam:
            py_args += ["--use_head_cam"]
        if self.action_space and self.action_space != "ctrl":
            py_args += ["--action_space", self.action_space]
        cmd_str = " ".join([self.eval_env_python] + [f'"{a}"' if " " in a else a for a in py_args])

        sbatch_script = f"""#!/bin/bash
#SBATCH --partition=fang,gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-high|gpu-mid
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output={log_path}
#SBATCH --error={log_path}
export MUJOCO_GL={self.mujoco_gl}
export PYTHONPATH=/home/ap977/GRILL/new_project/3D-Diffusion-Policy/3D-Diffusion-Policy:${{PYTHONPATH:-}}
{cmd_str}
"""
        # Use --wait to block until the job finishes; --kill-on-invalid-dep guards.
        # Pipe the script via stdin so we don't need a temp .sbatch file per call.
        proc = subprocess.run(
            ["sbatch", "--wait", "--parsable"],
            input=sbatch_script.encode(),
            capture_output=True,
        )
        if proc.returncode != 0:
            cprint(f"[EvalRunner] sbatch returned {proc.returncode}: {proc.stderr.decode()[-300:]}", "red")
            return proc.returncode
        # parsable → first line is job id
        job_id = proc.stdout.decode().strip().split(";")[0]
        # Read job exit code from `sacct`
        try:
            sa = subprocess.run(["sacct", "-j", job_id, "--format=ExitCode", "-n", "-X"],
                                capture_output=True, text=True)
            ec = sa.stdout.strip().split(":")[0] or "0"
            return int(ec)
        except Exception:
            return 0

    @staticmethod
    def _parse_log(log_path: str) -> dict:
        out = {"success": 0.0, "obj_xyz": None, "bin_xyz": None, "ok": False}
        try:
            with open(log_path) as f:
                txt = f.read()
        except FileNotFoundError:
            return out
        m = re.search(
            r"\[FINAL\]\s*ball_in_bin=(True|False)\s*ball_xyz=\[\s*([-\d.eE\s]+)\]\s*bin_xyz=\[\s*([-\d.eE\s]+)\]",
            txt,
        )
        if not m:
            return out
        out["ok"] = True
        out["success"] = 1.0 if m.group(1) == "True" else 0.0
        out["obj_xyz"] = np.array([float(v) for v in m.group(2).split()], dtype=np.float32)
        out["bin_xyz"] = np.array([float(v) for v in m.group(3).split()], dtype=np.float32)
        return out

    # -------------------------------------------------------------------- run

    def run(self, policy: BasePolicy) -> Dict:
        if not self.eval_episodes:
            return {"test_mean_score": 0.0}

        ckpt_path = self._save_temp_ckpt(policy)
        per_ep = []

        # Run subprocesses in parallel — they're osmesa CPU rendering bound,
        # so multiple can share the GPU without much contention.
        from concurrent.futures import ThreadPoolExecutor, as_completed
        cprint(
            f"[EvalRunner] launching {len(self.eval_episodes)} closed-loop evals in parallel "
            f"(steps={self.steps})",
            "cyan",
        )

        def _one_eval(ep: dict):
            tag = ep["name"]
            log_path = os.path.join(self.output_dir, f"eval_{tag}.log")
            mp4_path = os.path.join(self.output_dir, f"eval_{tag}.mp4")
            rc = self._run_closed_loop(ckpt_path, ep, log_path, mp4_path)
            parsed = self._parse_log(log_path)
            d_cm = (
                float(np.linalg.norm(parsed["obj_xyz"][:2] - parsed["bin_xyz"][:2])) * 100
                if parsed["ok"] else float("nan")
            )
            return (tag, parsed["success"], d_cm, mp4_path, log_path, rc)

        # Each eval is now its own sbatch job on a separate GPU node — no
        # contention with training, so we can dispatch all in parallel.
        max_par = max(1, len(self.eval_episodes))
        with ThreadPoolExecutor(max_workers=max_par) as ex:
            futures = [ex.submit(_one_eval, ep) for ep in self.eval_episodes]
            for fut in as_completed(futures):
                tag, suc, d_cm, mp4, log, rc = fut.result()
                cprint(
                    f"[EvalRunner] {tag}: rc={rc} success={suc:.0f}  obj→bin={d_cm:.1f}cm",
                    "green" if suc > 0 else "yellow",
                )
                per_ep.append((tag, suc, d_cm, mp4, log))

        # Aggregate
        n = len(per_ep)
        sr = float(np.mean([x[1] for x in per_ep]))
        d_arr = np.array([x[2] for x in per_ep], dtype=float)
        med_d = float(np.nanmedian(d_arr))
        mean_d = float(np.nanmean(d_arr))
        p25_d = float(np.nanpercentile(d_arr, 25))
        log_data: Dict = {
            "test_mean_score": sr,
            "eval_success_rate": sr,
            "eval_obj_to_bin_cm_median": med_d,
            "eval_obj_to_bin_cm_mean": mean_d,
            "eval_obj_to_bin_cm_p25": p25_d,
        }
        for tag, suc, d, _, _ in per_ep:
            log_data[f"eval/{tag}/success"] = suc
            log_data[f"eval/{tag}/obj_to_bin_cm"] = d

        if self.log_video:
            try:
                import wandb
                for tag, _, _, mp4_path, _ in per_ep:
                    if os.path.exists(mp4_path) and os.path.getsize(mp4_path) > 0:
                        log_data[f"eval/{tag}/video"] = wandb.Video(mp4_path, fps=30, format="mp4")
            except Exception as e:
                cprint(f"[EvalRunner] could not attach wandb.Video: {e}", "yellow")

        cprint(f"[EvalRunner] success_rate={sr:.2f} ({sum(int(s) for _,s,_,_,_ in per_ep)}/{n})  "
               f"median obj→bin={med_d:.1f}cm", "cyan")
        return log_data
