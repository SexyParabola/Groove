"""State dataclass and all update functions."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# ── Dataclass ─────────────────────────────────────────────────────────────────

@dataclass
class State:
    # Raw onset history — rolling window, last N seconds
    onsets: deque = field(default_factory=lambda: deque(maxlen=512))

    # Tempo estimation
    bpm_estimate: float = 0.0
    bpm_variance: float = 1.0       # high until we have data
    ioi_history: deque = field(default_factory=lambda: deque(maxlen=32))

    # Beat grid
    beat_phase: float = 0.0         # 0.0–1.0, position within current beat
    bar_phase: float = 0.0          # 0.0–1.0, position within current bar
    beats_per_bar: int = 4
    subdivision: int = 16           # steps per beat

    # Pattern model — shape (subdivision * beats_per_bar,)
    density_map: np.ndarray = field(default_factory=lambda: np.zeros(64, dtype=float))
    density_map_confidence: float = 0.0
    pattern_autocorr: float = 0.0

    # Last bar snapshot for autocorr calculation
    _last_bar_map: Optional[np.ndarray] = field(default=None, repr=False)
    _last_bar_number: int = field(default=-1, repr=False)

    # System output history
    system_onsets: deque = field(default_factory=lambda: deque(maxlen=512))

    # ζ tracking
    zeta_current: float = 0.0
    zeta_history: deque = field(default_factory=lambda: deque(maxlen=32))

    # Reference time for beat grid anchoring (nanoseconds, set on first onset)
    _grid_anchor_t: Optional[int] = field(default=None, repr=False)

    # Config snapshot (filled at init by groove_agent)
    bpm_min: float = 40.0
    bpm_max: float = 240.0

    def reset_density_map(self) -> None:
        n = self.subdivision * self.beats_per_bar
        self.density_map = np.zeros(n, dtype=float)
        self.density_map_confidence = 0.0

    def __post_init__(self) -> None:
        self.reset_density_map()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _beat_duration_ns(state: State) -> float:
    """Returns beat duration in nanoseconds. 0 if BPM unknown."""
    if state.bpm_estimate <= 0:
        return 0.0
    return 60_000_000_000.0 / state.bpm_estimate


def _bar_duration_ns(state: State) -> float:
    return _beat_duration_ns(state) * state.beats_per_bar


# ── Tempo estimation ──────────────────────────────────────────────────────────

def update_tempo(state: State, new_onset_t: int) -> None:
    if not state.onsets:
        return

    ioi = new_onset_t - state.onsets[-1]["t"]

    # plausible range: 40–240 BPM inter-beat intervals in nanoseconds
    # but IOIs can be subdivisions — accept anything >= a 16th note at 240 BPM
    # 60e9 / 240 / 4 ≈ 62.5ms minimum; 60e9 / 40 ≈ 1500ms maximum
    ns_min = int(60_000_000_000 / state.bpm_max / 4)
    ns_max = int(60_000_000_000 / state.bpm_min)

    if ns_min < ioi < ns_max:
        state.ioi_history.append(ioi)

    if len(state.ioi_history) < 4:
        return

    mean_ioi = float(np.mean(state.ioi_history))
    std_ioi = float(np.std(state.ioi_history))

    # Treat mean IOI as beat or subdivision — snap to nearest musical multiple
    # by testing beat = mean_ioi * k for k in {1, 2, 4} and picking best fit
    best_bpm: Optional[float] = None
    best_var: float = 1.0
    for divisor in (1, 2, 4):
        candidate_beat_ns = mean_ioi * divisor
        candidate_bpm = 60_000_000_000.0 / candidate_beat_ns
        if state.bpm_min <= candidate_bpm <= state.bpm_max:
            var = std_ioi / mean_ioi
            if best_bpm is None or var < best_var:
                best_bpm = candidate_bpm
                best_var = var

    if best_bpm is not None:
        # Smooth update — don't jump instantly
        alpha = 0.3
        if state.bpm_estimate <= 0:
            state.bpm_estimate = best_bpm
        else:
            state.bpm_estimate = (1 - alpha) * state.bpm_estimate + alpha * best_bpm
        state.bpm_variance = best_var


# ── Beat grid / PLL ───────────────────────────────────────────────────────────

def update_beat_grid(state: State, onset_t: int) -> None:
    if state.bpm_estimate <= 0:
        return

    bd = _beat_duration_ns(state)

    if state._grid_anchor_t is None:
        state._grid_anchor_t = onset_t

    elapsed = onset_t - state._grid_anchor_t
    # Fractional position within beat
    raw_beat_phase = (elapsed % bd) / bd
    # Phase error: distance to nearest beat
    phase_error = raw_beat_phase - round(raw_beat_phase)
    # PLL correction — small learning rate
    state.beat_phase = (state.beat_phase + phase_error * 0.1) % 1.0

    # Bar phase
    bar_dur = _bar_duration_ns(state)
    state.bar_phase = (elapsed % bar_dur) / bar_dur


# ── Bar position computation ──────────────────────────────────────────────────

def compute_bar_position(state: State, onset_t: int) -> int:
    """Return the step index (0..subdivision*beats_per_bar-1) for onset_t."""
    if state._grid_anchor_t is None or state.bpm_estimate <= 0:
        return 0

    bar_dur = _bar_duration_ns(state)
    if bar_dur <= 0:
        return 0

    n = state.subdivision * state.beats_per_bar
    elapsed = onset_t - state._grid_anchor_t
    pos = int((elapsed % bar_dur) / bar_dur * n)
    return max(0, min(pos, n - 1))


def _current_bar_number(state: State, t: int) -> int:
    """Which bar number are we in (counting from 0)."""
    if state._grid_anchor_t is None or state.bpm_estimate <= 0:
        return 0
    bar_dur = _bar_duration_ns(state)
    if bar_dur <= 0:
        return 0
    return int((t - state._grid_anchor_t) / bar_dur)


# ── Density map ───────────────────────────────────────────────────────────────

def update_density_map(state: State, onset_t: int) -> None:
    if state.bpm_estimate <= 0:
        return

    pos = compute_bar_position(state, onset_t)
    n = len(state.density_map)
    if n != state.subdivision * state.beats_per_bar:
        state.reset_density_map()

    state.density_map[pos] += 1.0

    total = state.density_map.sum()
    if total > 0:
        # Don't normalize in-place — keep raw counts for confidence calc
        pass

    bars_observed = len(state.onsets) / max(1, state.subdivision * state.beats_per_bar)
    state.density_map_confidence = min(1.0, bars_observed / 8.0)

    # Check for bar boundary to update autocorr
    bar_num = _current_bar_number(state, onset_t)
    if bar_num != state._last_bar_number:
        _update_autocorr(state)
        state._last_bar_number = bar_num


def _update_autocorr(state: State) -> None:
    """Cosine similarity of current density map to previous bar snapshot."""
    normalized = state.density_map / (state.density_map.sum() + 1e-9)
    if state._last_bar_map is not None:
        dot = float(np.dot(normalized, state._last_bar_map))
        norm_a = float(np.linalg.norm(normalized))
        norm_b = float(np.linalg.norm(state._last_bar_map))
        if norm_a > 0 and norm_b > 0:
            similarity = dot / (norm_a * norm_b)
        else:
            similarity = 0.0
        # Smooth
        state.pattern_autocorr = (
            0.7 * state.pattern_autocorr + 0.3 * similarity
        )
    state._last_bar_map = normalized.copy()


# ── Full update entry point ───────────────────────────────────────────────────

def update_state(state: State, event: dict) -> None:
    """Called on every incoming NoteOn event."""
    t = event["t"]
    state.onsets.append(event)
    update_tempo(state, t)
    update_beat_grid(state, t)
    update_density_map(state, t)


def normalized_density_map(state: State) -> np.ndarray:
    total = state.density_map.sum()
    if total > 0:
        return state.density_map / total
    return state.density_map.copy()
