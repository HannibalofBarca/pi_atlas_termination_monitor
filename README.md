# Pi-Atlas termination monitor

Online **completion** and **failure** detectors for Pi-Atlas subtasks. There are two layers:

- **Detectors**: models that turn camera frames (+ state) into a signal.
- **Heuristics**: rules that turn the signals into a fire time ("subtask done" / "subtask failing").

Thresholds are the final values tuned on real-robot eval rollouts.

```
termination_monitor/
  heuristics.py          streaming rules: Threshold, Gated, FirstAnswer, Deficit (cumulative, optional EMA), Surprise
  monitor.py             TerminationMonitor: routes detector outputs to the rules of a config
  config/recommended.yaml  detectors, rules and thresholds (rollout-tuned; holdout values in comments)
  data/t90.json          expected subtask duration (T90) per training prompt, for the deficit rules; the 102 prompts
  detectors/vfe.py       M1-M4 Pi-Atlas value functions / completion classifier (openpi, JAX)
  detectors/robometer.py M5 Robometer
  detectors/judges.py    M6 Guardian, M7 Qwen judge
openpi_patch/            model code for M1-M4 (patch on pi_atlas_value_functions @ 1abd250)
tests/                   equivalence with the offline eval code, unit tests, wrapper check
hf/                      model cards + upload script of the four Pi-Atlas checkpoints
```

## Models

| # | Detector (config name) | Weights | Signals | Called |
|---|---|---|---|---|
| M1 | Bellman history VFE, visual (`bellman_hist_vfe`) | [Hannibal52Barca/pi_atlas_bellman_history_vfe](https://huggingface.co/Hannibal52Barca/pi_atlas_bellman_history_vfe) | `progress`, `progress_ahead` | every frame |
| M2 | Bellman history VFE, spatial (`bellman_hist_vfe_spatial`) | [Hannibal52Barca/pi_atlas_bellman_history_vfe_spatial](https://huggingface.co/Hannibal52Barca/pi_atlas_bellman_history_vfe_spatial) | `progress`, `progress_ahead` | every frame |
| M3 | Base RECAP, visual term_st (`recap_visual`) | [Hannibal52Barca/pi_atlas_recap_term_st_visual](https://huggingface.co/Hannibal52Barca/pi_atlas_recap_term_st_visual) | `progress` | every frame |
| M4 | Completion-probability classifier, visual (`p_done_visual`) | [Hannibal52Barca/pi_atlas_completion_classifier_visual](https://huggingface.co/Hannibal52Barca/pi_atlas_completion_classifier_visual) | `p_done` = P(done within 1 s) | every frame |
| M5 | Robometer (`robometer`) | [lerobot/Robometer-4B](https://huggingface.co/lerobot/Robometer-4B) (upstream, zero-shot) | `progress`, `success` | asynchronous |
| M6 | Guardian (`guardian`) | [paulpacaud/guardian-vanilla](https://huggingface.co/paulpacaud/guardian-vanilla) (upstream) | `answer` (1 True / 0 False) | asynchronous |
| M7 | VLM-as-judge Qwen (`qwen_judge`) | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (upstream), Guardian's prompt | `answer` | asynchronous |

**M1–M4.** These are pi0.5 (PaliGemma) value models trained on `adityx23/pi-atlas-full-640p-spatialanno`, checkpoint 9999.
- Their code and configs: the openpi fork [pi_atlas_value_functions](https://github.com/HannibalofBarca/pi_atlas_value_functions) at `1abd250` plus `openpi_patch/pi_atlas_value_models.patch` from this repo (see Environments).
- `progress` = value + 1, in [0, 1].
- `progress_ahead` = the Bellman models' second head, i.e. their value 30 frames ahead.
- M2 takes the spatial target `[x, y, z]` (robot base frame, m) when it is known, and runs without it otherwise.
- All four expect the subtask as one of the 102 training prompts listed in `data/t90.json`.

**Online timing.**
- Per-frame models (M1–M4): an output's time is its frame's time.
- Asynchronous models (M5–M7): call again as soon as the previous call returns (Robometer at most every 0.5 s). An output's time is when the call returned, not when its frames were taken.

## Heuristics and thresholds

All thresholds live in `config/recommended.yaml`.

**How they were chosen:**
- **Data:** a grid search on 50% of the attempts (seed 0) of the real-robot eval rollouts, pooled across systems (Pi Atlas, SERF, pi05 baseline, DynaMem, BUMBLE).
- **Objective:** caught rate minus false rate, at 3 s tolerance.
- **Comments:** the "holdout" values in the comments are the original picks on the training-distribution holdout.
- **Untuned settings:** two pairings were not in the search, so they reuse the closest tuned setting:
  - M2 + classifier gated reuses M1 + classifier.
  - The Robometer EMA deficit reuses M3's.

**Completion**

| Rule | Applied to | Recommended | Holdout |
|---|---|---|---|
| Simple threshold: first signal > t | M1 progress | 0.95 | 0.9 |
| | M2 progress | 0.95 | 0.9 |
| | M3 progress | 0.85 | 0.9 |
| | M4 p_done | 0.6 | 0.2 |
| | M5 progress / success | 0.9 / 0.9 | 0.9 / 0.5 |
| Gated: once progress > g, fire at the first p_done (M4) > p | M1 + M4 | g 0.2, p 0.7 | 0.4, 0.2 |
| | M2 + M4 | g 0.2, p 0.7 | 0.4, 0.2 |
| | M3 + M4 | g 0.2, p 0.7 | 0.4, 0.2 |
| | M5 + M4 | g 0.4, p 0.7 | 0.4, 0.2 |
| First True | M6, M7 | – | – |

**Failure**

| Rule | Applied to | Recommended | Holdout |
|---|---|---|---|
| Cumulative deficit > x (progress·s) | M1 / M2 / M3 / M5 | 5 / 3 / 2 / 2 | 1 |
| Same on EMA progress (x, τ) | M1 / M2 / M3 / M5 | (5, 0.5 s) / (3, 1 s) / (3, 1 s) / (3, 1 s) | (1, 1 s) |
| Bellman surprise > s | M1 / M2 | 0.2 / 0.5 | 0.1 |
| First False | M6, M7 | – | – |

**Deficit.**
- Expected progress is `cap(t) = min(1, (t − subtask start) / T90(prompt))`.
- Each output adds `max(0, cap − progress) × dt` to a running sum. The sum resets when the policy regains control, i.e. after an intervention, and at a new subtask.
- The rule fires when the sum exceeds x.
- The sum is **cumulative**: catching up stops it growing but never lowers it.
- With τ > 0, progress is first smoothed by an EMA with time constant τ.

**Surprise.** The value the Bellman model predicted 1 s ago for now, minus the mean progress over the last second.

**Caveat on failure rules.** On the rollouts, no failure rule caught more teleop takeovers than it false-fired, even with thresholds searched on all the data. Treat them as experimental.

## Usage

```python
from termination_monitor import TerminationMonitor
from termination_monitor.detectors.vfe import VFEDetector

mon = TerminationMonitor.from_config(only=["p_done_visual.threshold", "bellman_hist_vfe.gated",
                                           "bellman_hist_vfe.deficit"])  # or from_config() for every rule
vfe, clf = VFEDetector("bellman_hist_vfe"), VFEDetector("p_done_visual")  # downloads from HF

vfe.reset_attempt(); clf.reset_attempt()
mon.subtask_start(t, "pick up the red chili")
# every frame (t = seconds since the attempt start):
out = {"bellman_hist_vfe": vfe(t, images, state21, prompt), "p_done_visual": clf(t, images, state21, prompt)}
for ev in mon.observe_many(t, out):            # same-frame outputs together: the gate opens before p_done is checked
    print(ev)                                  # {"rule": "p_done_visual.threshold", "kind": "completion", "t": 12.4}
# when an operator intervention ends:
mon.policy_resumed(t)
```

- **images:** `{"zed_left", "left_gripper", "right_gripper"}`, RGB uint8, any size.
- **state21:** the training `auxiliary.state_21` layout.
- **Asynchronous detectors** (Robometer, the judges): call `mon.observe(name, t_returned, signals)` when each call returns.
- **History frames:** for the history models (M1, M2), call `vfe.observe_base(t, base_image)` on frames you don't score, so their 8 s history stays complete.

## Environments

The detectors need incompatible environments. The heuristics need only `numpy`, `pyyaml` and `pillow`. Versions as evaluated:

| Detectors | Environment |
|---|---|
| Heuristics only | `pip install -e .` |
| M1–M4 | the openpi fork with this repo's patch (below), JAX + CUDA, `huggingface_hub`, then `pip install -e .`; openpi fetches the PaliGemma tokenizer on first use |
| M5 | Python 3.12, torch 2.11, transformers 5.8, qwen-vl-utils 0.0.14, lerobot 0.6.1 (Robometer model) |
| M6 | Python 3.10, torch 2.3.0+cu121, transformers 4.41.2, flash-attn 2.5.9.post1, and a clone of [Guardian-FailCot](https://github.com/paulpacaud/Guardian-FailCot) (evaluated at a3d3fa3) with `GUARDIAN_REPO` pointing to it |
| M7 | vLLM 0.34 (torch 2.14, transformers 5.22) and the Guardian-FailCot clone (for the prompt) |

**Installing the model code (M1–M4).** The four models need configs and model code (history input, completion bins, spatial
target, the `pi05_recap_sa_*` configs) that are shipped here as `openpi_patch/pi_atlas_value_models.patch`, against
[pi_atlas_value_functions](https://github.com/HannibalofBarca/pi_atlas_value_functions) at `1abd250`:

```bash
git clone https://github.com/HannibalofBarca/pi_atlas_value_functions.git && cd pi_atlas_value_functions
git checkout 1abd250 && git apply /path/to/pi_atlas_termination_monitor/openpi_patch/pi_atlas_value_models.patch
# then install it as openpi (uv sync / pip install -e .) and this repo on top: pip install -e /path/to/pi_atlas_termination_monitor
```

GPU memory: the M1–M4 models are ~3B parameters each (bf16), Guardian 8B, Qwen 27B (BF16, one 80 GB+ GPU), Robometer 4B.

## Tests

- **`tests/test_heuristics.py`:** unit tests of the rules; numpy only.
- **`tests/test_equivalence.py`** (development):
  - It replays the recorded eval rollouts through the streaming monitor and checks every fire against the offline rule code used for the evaluation: 7,932 windows, 0 mismatches.
  - One exception is handled explicitly. Offline scoring extends a takeover window by 5 s, and after a short intervention that runs into the next policy stretch, where the online rules have already re-armed. Windows are compared up to the next stretch start.
- **`tests/check_vfe_vs_eval.py`** (development): checks the VFE wrapper against the recorded eval outputs on a few frames. Differences are ≤ 0.013, from bf16 CPU vs GPU and float16 storage.
