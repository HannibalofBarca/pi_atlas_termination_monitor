---
license: apache-2.0
tags: [robotics, value-function, success-detection, pi0.5, openpi]
---
# Pi-Atlas completion-time classifier (visual)

Classifier of the time left until the subtask is done: 31 bins of 1 s (bin 0 = done within 1 s, bin 30 = not within 30 s), trained with a temporal-consistency (TD) term against its own prediction 30 frames later.

Part of the Pi-Atlas termination monitor: online completion and failure detection for Pi-Atlas subtasks.
Code, recommended thresholds and usage: https://github.com/HannibalofBarca/pi_atlas_termination_monitor

| | |
|---|---|
| openpi config | `pi05_recap_sa_pdone_td`: https://github.com/HannibalofBarca/pi_atlas_value_functions @ 1abd250 + `openpi_patch/pi_atlas_value_models.patch` of the monitor repo |
| Backbone | PaliGemma of pi05_base, fine-tuned (value / completion head) |
| Training data | `adityx23/pi-atlas-full-640p-spatialanno` (training split), 10k steps (checkpoint 9999), batch 64 |
| Inputs | three cameras (base `zed_left`, left and right wrist), state_21, prompt = training-vocabulary subtask |
| Outputs | P over 31 bins; p_done = P(bin 0) = P(done within 1 s) |

Files: `params/` (weights, Orbax), `assets/` (normalization statistics), `_CHECKPOINT_METADATA`. Load with the
openpi config above (`cfg.model.load(restore_params(<repo>/params))`), or through the monitor's detector wrapper.

Recommended rules (rollout-tuned thresholds; see the monitor's `config/recommended.yaml`): completion P(done now) > 0.6; used as the second stage of the gated rules (P > 0.7).
