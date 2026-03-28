"""Coincidence density (ζ) computation."""

from __future__ import annotations

import time
from collections import deque
from typing import Sequence


def compute_zeta(
    player_onsets: Sequence[dict],
    system_onsets: Sequence[dict],
    window_ns: int = 500_000_000,
    epsilon_ns: int = 30_000_000,
) -> float:
    """
    Coincidence density between player and system streams.

    Counts pairs (p, s) where both onsets fall within `window_ns` of now
    and |t_player - t_system| < epsilon_ns.

    Returns value in [0, 1]: coincidences / max_possible_pairs.
    """
    now = time.monotonic_ns()
    cutoff = now - window_ns

    recent_player = [o for o in player_onsets if o["t"] >= cutoff]
    recent_system = [o for o in system_onsets if o["t"] >= cutoff]

    if not recent_player or not recent_system:
        return 0.0

    coincidences = 0
    for p in recent_player:
        for s in recent_system:
            if abs(p["t"] - s["t"]) < epsilon_ns:
                coincidences += 1

    max_possible = len(recent_player) * len(recent_system)
    return coincidences / max_possible
