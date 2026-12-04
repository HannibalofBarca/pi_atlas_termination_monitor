"""Streaming completion / failure heuristics: feed detector outputs as they arrive, get a fire time back.

Every rule follows the same three calls:

    rule.reset_subtask(t0, prompt)   # a new subtask starts at time t0 (s); prompt = its training-vocabulary subtask
    rule.start_stretch(t)            # failure rules: the policy (re)gains control at t (call it at t0 too, and
                                     # whenever an operator intervention ends); completion rules ignore it
    fired = rule.update(t, **signals)  # one detector output at time t; returns t the first time the rule fires in
                                       # the current window, else None

Windows: a completion rule fires at most once per subtask; a failure rule at most once per policy stretch (it re-arms
at start_stretch). `t` is the time the output becomes available: the frame time for the per-frame models (VFEs,
classifier), the answer's arrival time for the asynchronous ones (Robometer, VLM judges). Pass outputs in time order.
When several signals share a timestamp (e.g. a VFE value and the classifier's P on the same frame), pass them in one
update call (or the gate signal first).

Signal names: `progress` (value + 1 for the VFEs, in [0, 1]; Robometer's progress), `progress_ahead` (the Bellman
models' second head: their value 30 frames ahead, + 1), `p_done` (classifier P(done now) = completion bin 0),
`success` (Robometer's success probability), `answer` (VLM judge: 1 True = subtask done, 0 False, -1 unparsed).

These are the rules of pi_atlas/tools/eval_rollouts_heuristics.py (pi_atlas_value_functions) in online form;
tests/test_equivalence.py checks they fire at exactly the offline times on the recorded eval rollouts.
"""
from __future__ import annotations

import json
import math
from collections import deque
from importlib import resources


# ---------------------------------------------------------------- T90 (expected duration) per training prompt
def load_t90() -> dict:
    return json.loads(resources.files("termination_monitor").joinpath("data/t90.json").read_text())


_T90 = None


def t90(prompt: str) -> float:
    """Expected duration (s) of a subtask: the 90th-percentile successful training duration for its prompt; prompts
    outside the training vocabulary get the all-subtask value. Never below 1 s."""
    global _T90
    if _T90 is None:
        _T90 = load_t90()
    p = _T90["prompts"].get(prompt)
    return max(p["t90_s"] if p else _T90["global_s"], _T90["min_s"])


# ---------------------------------------------------------------- base
class Rule:
    kind = "completion"  # or "failure"

    def __init__(self):
        self.fired = None
        self.lo = -math.inf

    def reset_subtask(self, t0: float, prompt: str = "") -> None:
        self.fired, self.lo, self.t0, self.prompt = None, t0, t0, prompt

    def start_stretch(self, t: float) -> None:
        if self.kind == "failure":
            self.fired, self.lo = None, t

    def update(self, t: float, **signals) -> float | None:
        if self.fired is not None:
            return None
        if self._step(t, signals):
            self.fired = t
            return t
        return None

    def _step(self, t, signals) -> bool:  # pragma: no cover
        raise NotImplementedError


# ---------------------------------------------------------------- completion
class Threshold(Rule):
    """Completion: first output with signal > thr (VFE progress, classifier p_done, Robometer progress / success)."""

    def __init__(self, signal: str, thr: float):
        super().__init__()
        self.signal, self.thr = signal, thr

    def _step(self, t, s):
        return self.signal in s and t >= self.lo and s[self.signal] > self.thr


class Gated(Rule):
    """Completion: the gate opens at the first gate_signal > gate (e.g. VFE progress); the rule then fires at the first
    signal > thr (classifier p_done) at or after the gate time."""

    def __init__(self, gate_signal: str, gate: float, signal: str, thr: float):
        super().__init__()
        self.gate_signal, self.gate, self.signal, self.thr = gate_signal, gate, signal, thr
        self.t_gate = None

    def reset_subtask(self, t0, prompt=""):
        super().reset_subtask(t0, prompt)
        self.t_gate = None

    def _step(self, t, s):
        if t < self.lo:
            return False
        if self.t_gate is None and self.gate_signal in s and s[self.gate_signal] > self.gate:
            self.t_gate = t
        return self.t_gate is not None and self.signal in s and t >= self.t_gate and s[self.signal] > self.thr


class FirstAnswer(Rule):
    """VLM judge: first True (completion) or first False (failure) answer."""

    def __init__(self, value: bool):
        super().__init__()
        self.value = 1 if value else 0
        self.kind = "completion" if value else "failure"

    def _step(self, t, s):
        return "answer" in s and t >= self.lo and s["answer"] == self.value


# ---------------------------------------------------------------- failure
class Deficit(Rule):
    """Failure: cumulative progress deficit against a linear schedule.

    Expected progress cap(t) = min(1, (t - subtask start) / T90(prompt)). Each output adds
    max(0, cap(t) - progress(t)) * (t - t_previous) to a running sum over the current policy stretch (it resets at
    start_stretch, i.e. after an intervention, and at a new subtask); the rule fires when the sum exceeds `deficit`
    (units: progress x seconds). The sum never decreases: catching up later stops it growing but keeps what was lost.
    tau > 0: progress is first smoothed by an exponential moving average with time constant tau (s), run from the
    subtask start (also through interventions)."""

    kind = "failure"

    def __init__(self, deficit: float, tau: float = 0.0, signal: str = "progress"):
        super().__init__()
        self.deficit, self.tau, self.signal = deficit, tau, signal

    def reset_subtask(self, t0, prompt=""):
        super().reset_subtask(t0, prompt)
        self.T, self.y, self.t_prev, self.acc = t90(prompt), None, None, 0.0

    def start_stretch(self, t):
        super().start_stretch(t)
        self.acc = 0.0

    def update(self, t, **signals):
        if self.signal not in signals or t < self.t0:
            return None
        p = float(signals[self.signal])
        if self.y is None or self.tau <= 0:
            self.y = p
        else:
            a = 1 - math.exp(-(t - self.t_prev) / self.tau)
            self.y = self.y + a * (p - self.y)
        dt = 0.0 if self.t_prev is None else t - self.t_prev
        self.t_prev = t
        if t >= self.lo:
            cap = min(1.0, (t - self.t0) / self.T)
            self.acc += max(0.0, cap - self.y) * dt
        if self.fired is None and t >= self.lo and self.acc > self.deficit:
            self.fired = t
            return t
        return None


class Surprise(Rule):
    """Failure (Bellman models): the value the model predicted 1 s ago for now (its 30-frame-ahead head, interpolated
    at t - 1 s) minus the mean progress over the last second, (t - 1, t]; fires when it exceeds `sig`. Needs 1 s of
    outputs in the subtask first."""

    kind = "failure"

    def __init__(self, sig: float):
        super().__init__()
        self.sig = sig

    def reset_subtask(self, t0, prompt=""):
        super().reset_subtask(t0, prompt)
        self.buf, self.t_first = deque(), None

    def update(self, t, **signals):
        if "progress" not in signals or "progress_ahead" not in signals or t < self.t0:
            return None
        self.buf.append((t, float(signals["progress"]), float(signals["progress_ahead"])))
        if self.t_first is None:
            self.t_first = t
        # keep the samples back to the last one at or before t - 1 (needed to interpolate there)
        while len(self.buf) > 1 and self.buf[1][0] <= t - 1:
            self.buf.popleft()
        if self.fired is not None or t < self.lo or t - 1 < self.t_first:
            return None
        recent = [p for ti, p, _ in self.buf if t - 1 < ti <= t]
        ma = sum(recent) / len(recent)
        prev = _interp(t - 1, self.buf)
        if prev is not None and prev - ma > self.sig:
            self.fired = t
            return t
        return None


def _interp(x, buf):
    """np.interp(x, times, progress_ahead, left=nan) over the buffered samples (None for nan)."""
    ts = [b[0] for b in buf]
    if x < ts[0]:
        return None
    for (t0, _, h0), (t1, _, h1) in zip(buf, list(buf)[1:]):
        if t0 <= x <= t1:
            return h0 if t1 == t0 else h0 + (h1 - h0) * (x - t0) / (t1 - t0)
    return buf[-1][2]
