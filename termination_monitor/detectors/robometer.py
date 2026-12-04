"""Robometer (lerobot/Robometer-4B, zero-shot) progress / success (M5), as evaluated
(pi_atlas/tools/eval_rollouts_robometer.py).

    from termination_monitor.detectors.robometer import RobometerDetector
    rbm = RobometerDetector()
    rbm.reset_subtask()                  # new subtask
    rbm.add_frame(base_image)            # every base-camera (zed_left) frame of the subtask, in order
    sig = rbm(prompt)                    # one call: {"progress": .., "success": ..}

One call sees 8 base-camera frames evenly spaced from the subtask's first frame to the latest one (fewer early in the
subtask), each resized with pad to 224x224, and the subtask text. Online it runs asynchronously: call again as soon
as the previous call returns (at most every 0.5 s); the output's time for the monitor is when the call returned.
Env: transformers + qwen-vl-utils + lerobot 0.6.1 with its Robometer model (see README).
"""
from __future__ import annotations

import numpy as np

from .images import resize_with_pad

NF = 8


class RobometerDetector:
    def __init__(self, model_id: str = "lerobot/Robometer-4B", device: str = "cuda"):
        import torch
        from lerobot.rewards.robometer.modeling_robometer import (ROBOMETER_INPUT_KEYS, RobometerRewardModel,
                                                                    decode_progress_outputs)
        from lerobot.rewards.robometer.processor_robometer import RobometerEncoderProcessorStep

        self.torch, self.dev, self.keys, self.decode = torch, device, ROBOMETER_INPUT_KEYS, decode_progress_outputs
        self.model = RobometerRewardModel.from_pretrained(model_id).to(device).eval()
        c = self.model.config
        self.c = c
        self.proc = RobometerEncoderProcessorStep(base_model_id=c.base_model_id, image_key=c.image_key,
                                                  task_key=c.task_key, max_frames=c.max_frames,
                                                  use_multi_image=c.use_multi_image,
                                                  use_per_frame_progress_token=c.use_per_frame_progress_token)
        self.reset_subtask()

    def reset_subtask(self):
        self.frames = []

    def add_frame(self, image) -> None:
        self.frames.append(resize_with_pad(np.asarray(image, np.uint8), 224, 224))

    def __call__(self, prompt: str) -> dict:
        if not self.frames:
            raise ValueError("no frames in this subtask yet")
        idx = np.unique(np.linspace(0, len(self.frames) - 1, NF).round().astype(int))
        enc = self.proc.encode_samples([(np.stack([self.frames[i] for i in idx]), prompt)])
        inputs = {k: (v.to(self.dev) if hasattr(v, "to") else v) for k, v in enc.items() if k in self.keys}
        with self.torch.no_grad():
            pl, sl = self.model._compute_rbm_logits(inputs)  # noqa: SLF001
        d = self.decode(pl, sl, is_discrete_mode=self.c.use_discrete_progress)
        p, s = np.clip(np.asarray(d["progress_pred"][0]), 0, 1), np.asarray(d["success_probs"][0])
        return {"progress": float(p[-1]), "success": float(s[-1])}
