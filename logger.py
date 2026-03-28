"""Session JSONL logger — one file per session."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


class SessionLogger:
    def __init__(self, session_dir: str = "./sessions") -> None:
        Path(session_dir).mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.path = os.path.join(session_dir, f"{ts}.jsonl")
        self._fh = open(self.path, "a", buffering=1)  # line-buffered
        print(f"[logger] Session log: {self.path}", flush=True)

    def log_tick(
        self,
        *,
        t: int,
        state_snapshot: dict[str, Any],
        action_scores: dict[str, float],
        action_taken: str,
        zeta_before: float,
        zeta_after: float,
        commands_sent: list[dict] | None = None,
    ) -> None:
        record = {
            "t": t,
            "event_type": "tick",
            "state_snapshot": state_snapshot,
            "action_scores": action_scores,
            "action_taken": action_taken,
            "zeta_before": zeta_before,
            "zeta_after": zeta_after,
            "commands_sent": commands_sent or [],
        }
        self._fh.write(json.dumps(record) + "\n")

    def log_event(self, event_type: str, data: dict[str, Any]) -> None:
        record = {"t": time.time_ns(), "event_type": event_type, **data}
        self._fh.write(json.dumps(record) + "\n")

    def close(self) -> None:
        self._fh.close()


def state_snapshot(state) -> dict[str, Any]:
    """Serialize the fields of State that are useful for offline analysis."""
    import numpy as np
    from state import normalized_density_map

    norm = normalized_density_map(state)
    return {
        "bpm_estimate": round(state.bpm_estimate, 3),
        "bpm_variance": round(state.bpm_variance, 4),
        "beat_phase": round(state.beat_phase, 4),
        "bar_phase": round(state.bar_phase, 4),
        "beats_per_bar": state.beats_per_bar,
        "subdivision": state.subdivision,
        "density_map": [round(float(v), 5) for v in norm],
        "density_map_confidence": round(state.density_map_confidence, 4),
        "pattern_autocorr": round(state.pattern_autocorr, 4),
        "onsets_count": len(state.onsets),
        "system_onsets_count": len(state.system_onsets),
        "zeta_current": round(state.zeta_current, 5),
        "zeta_history": [round(v, 5) for v in list(state.zeta_history)],
    }
