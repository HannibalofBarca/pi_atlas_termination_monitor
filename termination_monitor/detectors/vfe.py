"""Pi-Atlas value functions and completion classifier (M1-M4): per-frame signals for the monitor.

    from termination_monitor.detectors.vfe import VFEDetector
    det = VFEDetector("bellman_hist_vfe")                  # downloads Hannibal52Barca/pi_atlas_bellman_history_vfe
    det.reset_attempt()                                    # new attempt: clears the history buffer
    sig = det(t, images, state21, prompt, task="", target=None)
    # -> {"progress": .., "progress_ahead": ..} | {"progress": ..} | {"p_done": .., "probs": [31]}

Inputs per frame, exactly as in the eval (pi_atlas/tools/eval_rollouts_value.py):
  t         seconds since the attempt start (history frames are picked by time, so any frame rate works)
  images    {"zed_left": base, "left_gripper": .., "right_gripper": ..}, HxWx3 uint8 RGB (any size; resized with pad
            to 224x224 as in training)
  state21   the training auxiliary.state_21 layout (joints 14, grippers left/right, neck yaw/pitch, base vel 3); a NaN
            left gripper is replaced by its training mean
  prompt    the subtask in the training vocabulary (termination_monitor/data/t90.json lists the 102 prompts; other text
            works but was never trained on)
  target    spatial model only: [x, y, z] in the robot base frame (m), or None (prompt without target, as its
            no-target training mode)

Needs openpi = pi_atlas_value_functions @ 1abd250 + openpi_patch/pi_atlas_value_models.patch (see README), JAX with a GPU.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from ..monitor import load_config

CAMS = ("zed_left", "left_gripper", "right_gripper")


class VFEDetector:
    def __init__(self, name: str, checkpoint_dir: str | Path | None = None, config_path=None):
        import jax
        import jax.numpy as jnp
        import openpi.models.model as _model
        import openpi.training.config as _config
        from openpi import transforms as _transforms
        from openpi.policies import atlas_baseline_policy as _abp
        from openpi.shared import image_tools

        spec = load_config(config_path)["detectors"][name]
        if checkpoint_dir is None:
            from huggingface_hub import snapshot_download
            checkpoint_dir = snapshot_download(spec["hf_repo"])
        ckpt = Path(checkpoint_dir)
        cfg = _config.get_config(spec["openpi_config"])
        over = {"wrong_label_p": 0.0, "assets": dataclasses.replace(cfg.data.assets, assets_dir=str(ckpt / "assets"))}
        if getattr(cfg.data, "modality_dropout", None):
            over["modality_dropout"] = None
            if getattr(cfg.data, "modality_dropout_goto", None):
                over["modality_dropout_goto"] = None
        cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, **over))
        dc = cfg.data.create(cfg.assets_dirs, cfg.model)
        self.transform = _transforms.compose([*dc.repack_transforms.inputs, *dc.data_transforms.inputs,
                                              _transforms.Normalize(dc.norm_stats, use_quantiles=dc.use_quantile_norm),
                                              *dc.model_transforms.inputs])
        self.lg = np.float32(np.asarray(dc.norm_stats["state"].mean)[14])
        self.Observation, self.abp, self.jax = _model.Observation, _abp, jax
        self.spatial = bool(cfg.data.target_key)
        self.hist = (cfg.model.hist_frames, cfg.model.hist_stride / 30.0) if cfg.model.hist_frames else None
        self.extra = {k: v for k, v in (("value_h", np.float32(0)), ("agree", np.bool_(False)))
                      if (k == "value_h" and cfg.data.value_h_key) or (k == "agree" and cfg.data.next_key)}
        self.resize = jax.jit(lambda x: image_tools.resize_with_pad(x, 224, 224))
        model = cfg.model.load(_model.restore_params(ckpt / "params", dtype=jnp.bfloat16))
        self.predict = jax.jit(model.value_probs)
        self.K = cfg.model.completion_bins
        self.centers = None if self.K else np.linspace(cfg.model.v_min, cfg.model.v_max, cfg.model.num_bins, dtype=np.float32)
        self.reset_attempt()

    def reset_attempt(self):
        self._ht, self._hf = [], []  # base-camera history: times, 224x224 frames

    def observe_base(self, t: float, image) -> None:
        """Add a base-camera frame to the history buffer without running the model (history models only). __call__
        adds its own frame; use this for frames you do not score."""
        if self.hist:
            self._ht.append(float(t))
            self._hf.append(self._img(image))

    def _img(self, x):
        return np.asarray(self.resize(np.asarray(x, np.uint8)[None]))[0]

    def __call__(self, t: float, images: dict, state21, prompt: str, task: str = "", target=None) -> dict:
        imgs = {c: self._img(images[c]) for c in CAMS}
        state = np.asarray(state21, np.float32)[:21].copy()
        if np.isnan(state[14]):
            state[14] = self.lg
        item = {self.abp.STATE_KEY: np.nan_to_num(state), self.abp.ACTION_KEY: np.zeros(21, np.float32),
                "task": task, "subtask": prompt, "value": np.float32(0), "fast_ok": np.bool_(True),
                "negative": np.bool_(False), **self.extra,
                **{f"observation.images.{c}": imgs[c] for c in CAMS}}
        if self.spatial:
            item["target"] = (np.full(3, np.nan, np.float32) if target is None else np.asarray(target, np.float32))
        if self.hist:
            if not self._ht or self._ht[-1] != float(t):
                self._ht.append(float(t))
                self._hf.append(imgs["zed_left"])
            n, dt = self.hist
            when = t - dt * np.arange(n, 0, -1)
            ok = when >= 0
            j = np.clip(np.searchsorted(np.asarray(self._ht), when, side="right") - 1, 0, None)
            h = np.stack([self._hf[k] for k in j]).copy()
            h[~ok] = 0
            item["history"], item["history_mask"] = h, ok
            keep = np.searchsorted(np.asarray(self._ht), t - dt * n - 1.0)  # older frames are never needed again
            if keep > 0:
                self._ht, self._hf = self._ht[keep:], self._hf[keep:]
        x = self.transform(item)
        obs = self.Observation.from_dict(self.jax.tree.map(lambda a: np.asarray(a)[None], x))
        probs = np.asarray(self.predict(obs), np.float32)[0]  # [heads, bins]
        if self.K:
            p = probs[0] / probs[0].sum()
            return {"p_done": float(p[0]), "probs": p}
        v = probs @ self.centers
        out = {"progress": float(v[0] + 1)}
        if probs.shape[0] == 2:
            out["progress_ahead"] = float(v[1] + 1)
        return out
