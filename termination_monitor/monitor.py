"""Wire detector outputs to the heuristics of a config (default: config/recommended.yaml).

    from termination_monitor import TerminationMonitor
    mon = TerminationMonitor.from_config()                 # every rule in recommended.yaml
    mon = TerminationMonitor.from_config(only=["p_done_visual.threshold", "bellman_hist_vfe.deficit"])

    mon.subtask_start(t, prompt)            # new subtask (training-vocabulary prompt) at time t
    mon.policy_resumed(t)                   # an operator intervention ended at t (failure rules re-arm)
    for ev in mon.observe("bellman_hist_vfe", t, {"progress": 0.83, "progress_ahead": 0.9}):
        print(ev)                           # {"rule": ..., "kind": "completion" | "failure", "t": ...}

Gated rules take the gate signal from their first input (VFE or Robometer progress) and p_done from the second (the
classifier). Outputs of different detectors at the same time t (e.g. a VFE and the classifier on one frame) should be
passed together with observe_many(t, {detector: signals}), so the gate opens before p_done is checked.
"""
from __future__ import annotations

from importlib import resources
from pathlib import Path

import yaml

from . import heuristics as H

RULES = {"Threshold": H.Threshold, "Gated": H.Gated, "FirstAnswer": H.FirstAnswer, "Deficit": H.Deficit,
         "Surprise": H.Surprise}


def load_config(path: str | Path | None = None) -> dict:
    text = (Path(path).read_text() if path else
            resources.files("termination_monitor").joinpath("config/recommended.yaml").read_text())
    return yaml.safe_load(text)


def make_rule(spec: dict) -> H.Rule:
    kw = {k: v for k, v in spec.items() if k not in ("rule", "inputs")}
    return RULES[spec["rule"]](**kw)


class TerminationMonitor:
    def __init__(self, rules: dict[str, tuple[H.Rule, list[str]]]):
        self.rules = rules  # name -> (rule, input detector names)

    @classmethod
    def from_config(cls, path=None, only: list[str] | None = None):
        cfg = load_config(path)
        rules = {}
        for kind in ("completion", "failure"):
            for name, spec in (cfg.get(kind) or {}).items():
                if only is None or name in only:
                    rules[name] = (make_rule(spec), list(spec["inputs"]))
        return cls(rules)

    @property
    def detectors(self) -> set[str]:
        return {d for _, ins in self.rules.values() for d in ins}

    def subtask_start(self, t: float, prompt: str) -> None:
        for r, _ in self.rules.values():
            r.reset_subtask(t, prompt)
            r.start_stretch(t)

    def policy_resumed(self, t: float) -> None:
        for r, _ in self.rules.values():
            r.start_stretch(t)

    def observe(self, detector: str, t: float, signals: dict) -> list[dict]:
        return self.observe_many(t, {detector: signals})

    def observe_many(self, t: float, outputs: dict[str, dict]) -> list[dict]:
        events = []
        for name, (r, ins) in self.rules.items():
            if isinstance(r, H.Gated):  # gate signal from the first input only, the fired signal from the second only
                sig = {}
                if ins[0] in outputs and r.gate_signal in outputs[ins[0]]:
                    sig[r.gate_signal] = outputs[ins[0]][r.gate_signal]
                if ins[1] in outputs and r.signal in outputs[ins[1]]:
                    sig[r.signal] = outputs[ins[1]][r.signal]
            else:
                sig = {k: v for d in ins if d in outputs for k, v in outputs[d].items()}
            if not sig:
                continue
            ft = r.update(t, **sig)
            if ft is not None:
                events.append({"rule": name, "kind": r.kind, "t": ft})
        return events
