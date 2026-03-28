#!/usr/bin/env python3
"""
groove_agent.py — Main event loop.

Reads JSONL from stdin (from midi_capture), maintains State, scores actions,
writes output commands to stdout (back to midi_capture), logs everything.

Usage:
    ./target/release/midi_capture | python groove_agent.py --config config.toml
"""

from __future__ import annotations

import argparse
import json
import os
import select
import sys
import time
import tomllib
from collections import deque
from typing import Optional

import numpy as np

from actions import execute_complement, execute_mimic, sample_action, score_actions
from logger import SessionLogger, state_snapshot
from state import State, update_state, normalized_density_map
from zeta import compute_zeta


# ── Config loading ─────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def build_mimic_map(cfg: dict) -> dict[int, int]:
    raw = cfg.get("voices", {}).get("mimic_map", {})
    return {int(k): int(v) for k, v in raw.items()}


# ── Stdout writer ──────────────────────────────────────────────────────────────

def send_command(cmd: dict) -> None:
    """Write a MIDI output command to stdout for the Rust process."""
    sys.stdout.write(json.dumps(cmd) + "\n")
    sys.stdout.flush()


# ── Main loop ──────────────────────────────────────────────────────────────────

def run(config_path: str, log_path: Optional[str] = None) -> None:
    cfg = load_config(config_path)

    tick_interval = 1.0 / cfg.get("timing", {}).get("tick_rate_hz", 100)
    epsilon_ns = cfg.get("timing", {}).get("epsilon_ms", 30) * 1_000_000
    zeta_window_ns = cfg.get("timing", {}).get("zeta_window_ms", 500) * 1_000_000
    session_dir = cfg.get("logging", {}).get("session_dir", "./sessions")
    complement_pitch = cfg.get("voices", {}).get("complement_pitch", 42)
    mimic_map = build_mimic_map(cfg)

    state = State(
        subdivision=cfg.get("groove", {}).get("subdivision", 16),
        beats_per_bar=cfg.get("groove", {}).get("beats_per_bar", 4),
        bpm_min=float(cfg.get("groove", {}).get("bpm_range", [40, 240])[0]),
        bpm_max=float(cfg.get("groove", {}).get("bpm_range", [40, 240])[1]),
    )
    state.reset_density_map()

    logger = SessionLogger(session_dir if log_path is None else os.path.dirname(log_path))

    print(f"[groove_agent] Starting. tick={tick_interval*1000:.1f}ms", file=sys.stderr, flush=True)
    logger.log_event("session_start", {"config": cfg})

    stdin_fd = sys.stdin.fileno()
    next_tick = time.monotonic() + tick_interval

    while True:
        # ── Drain available stdin events ──────────────────────────────────────
        now_mono = time.monotonic()
        timeout = max(0.0, next_tick - now_mono)

        # Non-blocking read of all available lines before the next tick
        readable, _, _ = select.select([stdin_fd], [], [], timeout)
        events_this_tick: list[dict] = []

        if readable:
            # Read as many complete lines as are immediately available
            while True:
                r, _, _ = select.select([stdin_fd], [], [], 0)
                if not r:
                    break
                line = sys.stdin.readline()
                if not line:
                    print("[groove_agent] stdin closed, exiting.", file=sys.stderr)
                    logger.log_event("session_end", {})
                    logger.close()
                    return
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    print(f"[groove_agent] bad JSON: {line}", file=sys.stderr)
                    continue

                if event.get("type") == "note_on":
                    events_this_tick.append(event)

        # ── Process events ────────────────────────────────────────────────────
        for event in events_this_tick:
            update_state(state, event)

        # ── Tick: score + act ─────────────────────────────────────────────────
        if time.monotonic() >= next_tick:
            next_tick += tick_interval

            zeta_before = state.zeta_current
            state.zeta_current = compute_zeta(
                state.onsets,
                state.system_onsets,
                window_ns=zeta_window_ns,
                epsilon_ns=epsilon_ns,
            )
            state.zeta_history.append(state.zeta_current)

            scores = score_actions(state)
            action = sample_action(scores)
            commands: list[dict] = []

            if action == "mimic":
                cmd = execute_mimic(state, mimic_map)
                if cmd:
                    commands.append(cmd)
                    send_command(cmd)

            elif action == "complement":
                cmds = execute_complement(state, complement_pitch)
                for cmd in cmds:
                    commands.append(cmd)
                    send_command(cmd)

            # silence: do nothing

            snap = state_snapshot(state)
            logger.log_tick(
                t=time.time_ns(),
                state_snapshot=snap,
                action_scores=scores,
                action_taken=action,
                zeta_before=zeta_before,
                zeta_after=state.zeta_current,
                commands_sent=commands,
            )


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Groove agent")
    parser.add_argument("--config", default="config.toml", help="Path to config.toml")
    parser.add_argument("--log", default=None, help="Override session log path")
    args = parser.parse_args()

    try:
        run(args.config, args.log)
    except KeyboardInterrupt:
        print("\n[groove_agent] Interrupted.", file=sys.stderr)
        sys.exit(0)


if __name__ == "__main__":
    main()
