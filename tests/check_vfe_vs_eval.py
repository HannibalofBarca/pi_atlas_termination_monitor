"""Dev check: the VFE wrapper reproduces the recorded eval outputs (eval_rollouts_value.py) on a few frames of one
cached rollout attempt. Runs on CPU (slow) or GPU.

    python tests/check_vfe_vs_eval.py NAME CKPT_DIR [N_FRAMES]
"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from termination_monitor.detectors.vfe import CAMS, VFEDetector  # noqa: E402

R = Path("/scratch/as20424/projects/pi_atlas/eval_comparison_20261203")
G = "pi_atlas_full_j22-step49999"
REC = {"bellman_hist_vfe": "pi05_recap_sa_hist8_h30_bellman", "bellman_hist_vfe_spatial": "pi05_recap_sa_hist8_h30_bellman_target",
       "recap_visual": "pi05_recap_sa_term_st", "p_done_visual": "pi05_recap_sa_pdone_td"}
name, ckpt = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 3
rec = np.load(R / "results" / G / f"{REC[name]}_9999.npz")
atts = list(rec["atts"])
a = atts[0]
d = R / "cache" / G / a
m = np.load(d / "meta.npz")
segs = json.load(open(d / "segments.json"))
cams = {c: np.load(d / f"{c}.npy", mmap_mode="r") for c in CAMS}
rows = np.flatnonzero(rec["att"] == 0)
pick = rows[np.linspace(len(rows) // 4, len(rows) - 1, n).astype(int)]
det = VFEDetector(name, checkpoint_dir=ckpt)
det.reset_attempt()
last = -1
for r in pick:
    f = int(rec["frame"][r])
    for k in range(last + 1, f):
        det.observe_base(float(m["time"][k]), cams["zed_left"][k])
    last = f
    seg = segs[int(m["seg"][f])]
    tg = m["target"][f]
    out = det(float(m["time"][f]), {c: np.asarray(cams[c][f]) for c in CAMS}, m["state"][f], seg["subtask"],
              task=seg["task"], target=None if not np.isfinite(tg).all() else tg)
    want = {"p_done": float(rec["probs"][r][0])} if "value" not in rec.files else \
        {"progress": float(rec["value"][r]) + 1, **({"progress_ahead": float(rec["value_h"][r]) + 1} if "value_h" in rec.files else {})}
    print(f"t={m['time'][f]:.1f} {seg['subtask']}: wrapper {({k: round(v, 4) for k, v in out.items() if k != 'probs'})}  eval {({k: round(v, 4) for k, v in want.items()})}", flush=True)
