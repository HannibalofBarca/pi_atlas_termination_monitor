---
license: apache-2.0
tags: [robotics, value-function, success-detection, pi0.5, openpi]
---
# Pi-Atlas Bellman history VFE (spatial)

As the visual Bellman history VFE, with the spatial target (x y z in the robot base frame, m) appended to the prompt as " {x y z}" when one is known, trained with modality dropout (full 0.4 / no target 0.1 / no base camera 0.15 / no wrist cameras 0.15 / no cameras 0.2).

Part of the Pi-Atlas termination monitor: online completion and failure detection for Pi-Atlas subtasks.
Code, recommended thresholds and usage: https://github.com/HannibalofBarca/pi_atlas_termination_monitor

| | |
|---|---|
| openpi config | `pi05_recap_sa_hist8_h30_bellman_target`: https://github.com/HannibalofBarca/pi_atlas_value_functions @ 1abd250 + `openpi_patch/pi_atlas_value_models.patch` of the monitor repo |
| Backbone | PaliGemma of pi05_base, fine-tuned (value / completion head) |
| Training data | `adityx23/pi-atlas-full-640p-spatialanno` (training split), 10k steps (checkpoint 9999), batch 64 |
| Inputs | three cameras (base `zed_left`, left and right wrist), state_21, prompt = training-vocabulary subtask; target " {x y z}" appended when known; plus the base camera at t − 0.5 s × (16..1) |
| Outputs | progress = value + 1 in [0, 1]; progress_ahead = value 30 frames ahead + 1 |

Files: `params/` (weights, Orbax), `assets/` (normalization statistics), `_CHECKPOINT_METADATA`. Load with the
openpi config above (`cfg.model.load(restore_params(<repo>/params))`), or through the monitor's detector wrapper.

Recommended rules (rollout-tuned thresholds; see the monitor's `config/recommended.yaml`): completion progress > 0.95, gated with the visual classifier (progress > 0.2, then P(done now) > 0.7); failure cumulative deficit > 3 (EMA 1 s variant: > 3), Bellman surprise > 0.5.
