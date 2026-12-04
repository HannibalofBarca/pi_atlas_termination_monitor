"""Unit tests of the streaming rules (numpy-free; run with pytest or python)."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from termination_monitor import Deficit, FirstAnswer, Gated, Surprise, TerminationMonitor, Threshold, t90  # noqa: E402

P = "pick up the red chili"


def run(rule, samples, stretches=()):
    rule.reset_subtask(0.0, P)
    rule.start_stretch(0.0)
    fires = []
    for t, s in samples:
        for lo in stretches:
            if lo == t:
                rule.start_stretch(lo)
        f = rule.update(t, **s)
        if f is not None:
            fires.append(f)
    return fires


def test_threshold_fires_once():
    assert run(Threshold("p_done", .6), [(0, {"p_done": .1}), (1, {"p_done": .7}), (2, {"p_done": .9})]) == [1]


def test_gated_needs_gate_first():
    s = [(0, {"progress": .1, "p_done": .9}), (1, {"progress": .3, "p_done": .5}), (2, {"progress": .3, "p_done": .8})]
    assert run(Gated("progress", .2, "p_done", .7), s) == [2]


def test_first_answer():
    s = [(0, {"answer": -1}), (1, {"answer": 0}), (2, {"answer": 1})]
    assert run(FirstAnswer(True), s) == [2] and run(FirstAnswer(False), s) == [1]


def test_deficit_is_cumulative_and_resets_per_stretch():
    T = t90(P)
    # progress stays 0: shortfall = t / T, integral up to t ~ t^2 / (2T)
    s = [(float(t), {"progress": 0.0}) for t in range(0, 40)]
    f = run(Deficit(2.0), s)
    assert f and abs(f[0] ** 2 / (2 * T) - 2.0) < f[0] / T + 1e-9
    # catching up does not lower the sum: a deficit that fired stays fired; a new stretch re-arms from zero
    s2 = [(float(t), {"progress": 0.0 if t < 30 else 1.0}) for t in range(0, 60)]
    assert len(run(Deficit(2.0), s2)) == 1
    assert len(run(Deficit(2.0), s2, stretches=(35.0,))) == 1  # after 35 s progress is 1: no new deficit


def test_surprise():
    s = [(t / 10, {"progress": .8 if t < 20 else .2, "progress_ahead": .8}) for t in range(0, 40)]
    f = run(Surprise(.3), s)
    assert f and 2.0 <= f[0] <= 2.5


def test_monitor_routes_gate_and_classifier():
    mon = TerminationMonitor.from_config(only=["bellman_hist_vfe.gated"])
    mon.subtask_start(0.0, P)
    assert mon.observe_many(0.0, {"bellman_hist_vfe": {"progress": .1, "progress_ahead": .1}, "p_done_visual": {"p_done": .9}}) == []
    ev = mon.observe_many(1.0, {"bellman_hist_vfe": {"progress": .3, "progress_ahead": .3}, "p_done_visual": {"p_done": .9}})
    assert ev == [{"rule": "bellman_hist_vfe.gated", "kind": "completion", "t": 1.0}]


def test_config_loads_every_rule():
    mon = TerminationMonitor.from_config()
    assert len(mon.rules) == 24
    assert mon.detectors == {"bellman_hist_vfe", "bellman_hist_vfe_spatial", "recap_visual", "p_done_visual",
                             "robometer", "guardian", "qwen_judge"}


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
