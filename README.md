# groove_prototype

Drum groove system based on Anna Taranova's Ψ-model of synchronicity. Listens to a drum pad and grooves with the player by maximizing coincidence density (ζ).

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│  MIDI drum pad  →  [Rust: midi_capture]  →  stdout JSONL │
│                                                          │
│  stdin JSONL    →  [Rust: midi_capture]  →  MIDI output  │
│         ↑                                        ↑       │
│         └────── [Python: groove_agent] ──────────┘       │
└──────────────────────────────────────────────────────────┘
```

The Rust binary is a dumb timestamped pipe. All musical intelligence lives in Python.

## Quick start

```bash
# List MIDI ports (the binary prints them at startup):
MIDI_INPUT=list MIDI_OUTPUT=list cargo run --release

# Run with default ports (index 0):
./run.sh

# Specify ports by name substring or index:
MIDI_INPUT="drum" MIDI_OUTPUT="ableton" ./run.sh

# Or pass directly:
./target/release/midi_capture --input "drum" --output "ableton" \
    | python groove_agent.py --config config.toml
```

## Files

| File | Purpose |
|------|---------|
| `src/main.rs` | Rust MIDI capture + scheduled output |
| `groove_agent.py` | Main event loop: reads events, ticks action loop |
| `state.py` | `State` dataclass + all update functions |
| `actions.py` | Action scoring (softmax) + execution (mimic/complement) |
| `zeta.py` | ζ (coincidence density) computation |
| `logger.py` | Per-session JSONL logging |
| `config.toml` | All configuration |
| `run.sh` | Launch script |

## Action space

| Action | When it dominates | What it does |
|--------|------------------|--------------|
| `silence` | High uncertainty (low density_map_confidence) | Nothing |
| `mimic` | Pattern stabilizing, ζ low | Copies last onset +1 beat |
| `complement` | Dense pattern known, autocorr high | Plays into lowest-density gaps |

## ζ (zeta)

Coincidence density — fraction of (player, system) onset pairs within a rolling window that are temporally coincident (within `epsilon_ms`). The system's one objective is to maximize this over time.

## Session logs

Each run writes `./sessions/YYYY-MM-DD_HH-MM-SS.jsonl`. Each line:

```json
{
  "t": 1234567890,
  "event_type": "tick",
  "state_snapshot": { "bpm_estimate": 120.5, "density_map": [...], ... },
  "action_scores": { "silence": 0.7, "mimic": 0.25, "complement": 0.05 },
  "action_taken": "silence",
  "zeta_before": 0.12,
  "zeta_after": 0.12,
  "commands_sent": []
}
```

## Dependencies

**Rust:** `midir`, `serde`, `serde_json`

**Python:** `numpy`, `tomllib` (stdlib ≥3.11)

```bash
pip install numpy
```

## Configuration

See `config.toml`. Key parameters:

- `midi.input_port` / `midi.output_port` — substring match on port name, or integer index
- `timing.tick_rate_hz` — action loop rate (default 100 Hz)
- `timing.epsilon_ms` — coincidence window for ζ (default 30ms)
- `voices.mimic_map` — player pitch → system pitch remapping
- `voices.complement_pitch` — which drum voice fills the gaps
