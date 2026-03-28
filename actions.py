"""Action scoring and execution."""

from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np

from state import State, normalized_density_map, compute_bar_position, _beat_duration_ns, _bar_duration_ns


# ── Scoring ───────────────────────────────────────────────────────────────────

def score_actions(state: State) -> dict[str, float]:
    """
    Score each action by expected ζ contribution. Returns a probability
    distribution over {silence, mimic, complement} via softmax.
    """
    scores: dict[str, float] = {}

    conf = state.density_map_confidence
    autocorr = state.pattern_autocorr
    zeta = state.zeta_current
    tempo_confidence = max(0.0, 1.0 - state.bpm_variance * 10.0)

    # SILENCE — safe baseline; dominant when we know little
    scores["silence"] = 1.0 - conf * autocorr

    # MIMIC — copy last onset shifted by one beat
    # Diminishing returns when ζ is already high
    scores["mimic"] = (
        conf
        * tempo_confidence
        * (1.0 - zeta)
    )

    # COMPLEMENT — play into gaps in density map
    # Requires confident pattern knowledge; diminishing returns capped at 0.1
    gap_confidence = conf * autocorr
    scores["complement"] = gap_confidence * (1.0 - zeta + 0.1)

    # Softmax
    vals = np.array(list(scores.values()), dtype=float)
    exp_vals = np.exp(vals - vals.max())   # subtract max for numerical stability
    probs = exp_vals / exp_vals.sum()

    return dict(zip(scores.keys(), probs.tolist()))


def sample_action(scores: dict[str, float]) -> str:
    names = list(scores.keys())
    probs = [scores[k] for k in names]
    idx = int(np.random.choice(len(names), p=probs))
    return names[idx]


# ── Execution helpers ─────────────────────────────────────────────────────────

def _now_wall_ns() -> int:
    """Wall clock nanoseconds from UNIX epoch — matches Rust's SystemTime."""
    import time as _t
    return _t.time_ns()


def _mean_velocity(state: State) -> int:
    if not state.onsets:
        return 80
    vels = [o["velocity"] for o in list(state.onsets)[-16:]]
    return max(1, min(127, int(sum(vels) / len(vels))))


# ── Action: mimic ─────────────────────────────────────────────────────────────

def execute_mimic(
    state: State,
    mimic_map: dict[int, int],
    duration_ms: int = 50,
) -> Optional[dict]:
    """
    Schedule a copy of the last player onset one beat in the future.
    Returns the output command dict, or None if preconditions aren't met.
    """
    if not state.onsets or state.bpm_estimate <= 0:
        return None

    bd = _beat_duration_ns(state)
    if bd <= 0:
        return None

    last = state.onsets[-1]
    src_pitch = last["pitch"]
    out_pitch = mimic_map.get(src_pitch, src_pitch)
    fire_at = _now_wall_ns() + int(bd)

    cmd = {
        "t": fire_at,
        "pitch": out_pitch,
        "velocity": last["velocity"],
        "duration_ms": duration_ms,
    }
    state.system_onsets.append({"t": fire_at, "pitch": out_pitch, "velocity": last["velocity"]})
    return cmd


# ── Action: complement ────────────────────────────────────────────────────────

def _complement_note_count(state: State) -> int:
    """
    Start sparse: 1 note/bar. Grow as ζ builds.
    Every 0.1 increase in zeta_current above 0 adds one more note,
    up to subdivision // 4.
    """
    base = 1
    extra = int(state.zeta_current / 0.1)
    cap = max(1, state.subdivision // 4)
    return min(base + extra, cap)


def execute_complement(
    state: State,
    complement_pitch: int,
    duration_ms: int = 50,
) -> list[dict]:
    """
    Schedule notes into the lowest-density gaps coming up in the next bar.
    Returns a list of output command dicts.
    """
    if state.bpm_estimate <= 0 or state.density_map_confidence < 0.1:
        return []

    norm = normalized_density_map(state)
    n = len(norm)
    bar_dur = _bar_duration_ns(state)
    if bar_dur <= 0:
        return []

    now_ns = _now_wall_ns()
    # Where are we in the bar right now?
    current_pos = compute_bar_position(state, now_ns)

    # Find lowest-density bins that are still ahead of us in this bar or in the next bar
    # Build a list of (density, bin_index) for bins ahead of current position
    step_dur_ns = bar_dur / n

    num_notes = _complement_note_count(state)

    # Consider the next full bar's worth of steps
    candidates = []
    for offset in range(1, n):
        bin_idx = (current_pos + offset) % n
        candidates.append((norm[bin_idx], bin_idx, offset))

    # Sort by density ascending — lowest density first
    candidates.sort(key=lambda x: x[0])

    cmds = []
    for density, bin_idx, offset in candidates[:num_notes]:
        fire_at = now_ns + int(offset * step_dur_ns)
        vel = _mean_velocity(state)
        cmd = {
            "t": fire_at,
            "pitch": complement_pitch,
            "velocity": vel,
            "duration_ms": duration_ms,
        }
        state.system_onsets.append({"t": fire_at, "pitch": complement_pitch, "velocity": vel})
        cmds.append(cmd)

    return cmds
