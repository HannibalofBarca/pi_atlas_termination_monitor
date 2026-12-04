"""The streaming rules (termination_monitor) fire at exactly the times of the offline rule code used for the eval
(pi_atlas/tools/eval_rollouts_heuristics.py in pi_atlas_value_functions), on the recorded real-robot eval rollouts.

Dev-only: needs that repo's tools and the recorded detector outputs (PI_ATLAS_TOOLS, default
~/git/pi_atlas/pi_atlas/tools; the results path is set there). Skips otherwise.

    python tests/test_equivalence.py        (or pytest)
"""
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from termination_monitor import TerminationMonitor, load_config  # noqa: E402

TOOLS = Path(os.environ.get("PI_ATLAS_TOOLS", Path.home() / "git/pi_atlas/pi_atlas/tools"))
SERIES = {"bellman_hist_vfe": "hist8 visual", "bellman_hist_vfe_spatial": "hist8 spatial", "recap_visual": "term_st visual",
          "p_done_visual": "pdone visual", "robometer": "Robometer", "guardian": "Guardian", "qwen_judge": "Qwen"}
SIG = {"prog": "progress", "progh": "progress_ahead", "p0": "p_done", "succ": "success"}
OFF = {"progress": "prog", "success": "succ", "p_done": "p0"}


def offline_rule(H, spec):
    k = [SERIES[d] for d in spec["inputs"]]
    r = spec["rule"]
    if r == "Threshold":
        return H.on(k[0], H.above(OFF[spec["signal"]], spec["thr"]))
    if r == "Gated":
        return H.gated(k[0], OFF[spec["gate_signal"]], spec["gate"], k[1], OFF[spec["signal"]], spec["thr"])
    if r == "FirstAnswer":
        return H.on(k[0], H.above("yes" if spec["value"] else "no", .5))
    if r == "Deficit":
        return H.on(k[0], H.vcap("prog", deficit=spec["deficit"], tau=spec.get("tau", 0.0)))
    if r == "Surprise":
        return H.on(k[0], H.surprise(spec["sig"]))
    raise ValueError(r)


def outputs(X, det, s):
    """[(t, signals)] of one detector inside a segment, as the monitor would receive them."""
    x = X[SERIES[det]].get((s["att"], s["id"]))
    if x is None:
        return []
    out = []
    for i, t in enumerate(x["t"]):
        if det in ("guardian", "qwen_judge"):
            sig = {"answer": 1 if x["yes"][i] > .5 else 0 if x["no"][i] > .5 else -1}
        else:
            sig = {SIG[k]: float(x[k][i]) for k in SIG if k in x}
        out.append((float(t), sig))
    return out


def stream(X, name, spec, s, kind, wins):
    """Feed one segment through a monitor holding only this rule; fires assigned to the windows [lo, hi)."""
    mon = TerminationMonitor.from_config(only=[name])
    ev = {}
    for d in spec["inputs"]:
        for t, sig in outputs(X, d, s):
            ev.setdefault(t, {})[d] = sig
    mon.subtask_start(s["start"], s["subtask"])
    los = sorted(lo for lo, hi in wins) if kind == "failure" else []
    fires = []
    j = 0
    for t in sorted(ev):
        while j < len(los) and t >= los[j]:
            if los[j] > s["start"]:
                mon.policy_resumed(los[j])
            j += 1
        fires += [e["t"] for e in mon.observe_many(t, ev[t])]
    return [next((f for f in fires if lo <= f < hi), None) for lo, hi in wins]


def test_equivalence():
    if not (TOOLS / "eval_rollouts_heuristics.py").exists():
        import pytest
        pytest.skip("offline rule code not available")
    sys.path.insert(0, str(TOOLS))
    import eval_rollouts_heuristics as H
    cfg = load_config()
    n_cmp = n_fire = n_overlap = 0
    bad = []
    for sysname, g in H.G.items():
        segs, comp, fail, X = H.load_system(g)
        for kind, wins_all in (("completion", comp), ("failure", fail)):
            for name, spec in cfg[kind].items():
                if not all(SERIES[d] in X for d in spec["inputs"]):
                    continue
                ref = offline_rule(H, spec)
                by_seg = {}
                for s, e, tau, lo, hi in wins_all:
                    by_seg.setdefault(id(s), (s, []))[1].append((lo, hi))
                for s, wins in by_seg.values():
                    # A takeover window runs to takeover + 5 s (scoring tolerance); after a short intervention that
                    # overlaps the next policy stretch, where the online rule has already re-armed. Compare on
                    # [lo, min(hi, next stretch start)): the part of the window that belongs to this stretch.
                    wins = sorted(wins)
                    cut = [(lo, min(hi, wins[k + 1][0]) if k + 1 < len(wins) else hi) for k, (lo, hi) in enumerate(wins)]
                    n_overlap += sum(c[1] < w[1] for c, w in zip(cut, wins))
                    wins = cut
                    got = stream(X, name, spec, s, kind, wins)
                    want = [ref(H.xs_for(X, s), s, lo, hi) for lo, hi in wins]
                    for w, (a, b) in zip(wins, zip(got, want)):
                        n_cmp += 1
                        n_fire += b is not None
                        if (a is None) != (b is None) or (a is not None and abs(a - float(b)) > 1e-6):
                            bad.append((sysname, name, s["att"][:6], s["id"], w, a, b))
    print(f"{n_cmp} windows compared ({n_fire} offline fires; {n_overlap} failure windows cut at the next stretch start), {len(bad)} mismatches")
    for b in bad[:20]:
        print("  MISMATCH", b)
    assert not bad


if __name__ == "__main__":
    test_equivalence()
