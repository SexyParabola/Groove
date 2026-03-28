use midir::{MidiInput, MidiInputPort, MidiOutput, MidiOutputConnection, MidiOutputPort};
use serde::{Deserialize, Serialize};
use std::io::{self, BufRead, Write};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

// ── Serialization types ──────────────────────────────────────────────────────

#[derive(Serialize)]
struct InEvent {
    t: u64,
    #[serde(rename = "type")]
    kind: &'static str,
    pitch: u8,
    velocity: u8,
    channel: u8,
}

#[derive(Deserialize)]
struct OutCommand {
    t: u64,          // wall clock nanoseconds (from UNIX epoch)
    pitch: u8,
    velocity: u8,
    duration_ms: u64,
    #[serde(default = "default_channel")]
    channel: u8,
}

fn default_channel() -> u8 {
    9
}

// ── Time helpers ─────────────────────────────────────────────────────────────

fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock before epoch")
        .as_nanos() as u64
}

// Spin-wait until wall clock reaches target_ns. Falls back to sleep for
// coarse waiting so we don't burn CPU for long intervals.
fn spin_until(target_ns: u64) {
    let slack_ns = 2_000_000u64; // spin only the last 2 ms
    loop {
        let now = now_ns();
        if now >= target_ns {
            break;
        }
        let remaining = target_ns - now;
        if remaining > slack_ns {
            thread::sleep(Duration::from_nanos(remaining - slack_ns));
        }
        // spin the last 2 ms for precision
    }
}

// ── Output scheduler ─────────────────────────────────────────────────────────

struct ScheduledNote {
    fire_at_ns: u64,
    note_off_at_ns: u64,
    pitch: u8,
    velocity: u8,
    channel: u8,
}

fn output_scheduler(
    conn: Arc<Mutex<MidiOutputConnection>>,
    queue: Arc<Mutex<Vec<ScheduledNote>>>,
) {
    loop {
        let now = now_ns();

        let mut to_fire: Vec<ScheduledNote> = Vec::new();
        {
            let mut q = queue.lock().unwrap();
            let mut remaining = Vec::new();
            for note in q.drain(..) {
                if note.fire_at_ns <= now + 1_000_000 {
                    // within 1ms — take it
                    to_fire.push(note);
                } else {
                    remaining.push(note);
                }
            }
            *q = remaining;
        }

        for note in to_fire {
            spin_until(note.fire_at_ns);

            let on_msg = [0x90 | (note.channel & 0x0F), note.pitch, note.velocity];
            {
                let mut c = conn.lock().unwrap();
                let _ = c.send(&on_msg);
            }

            // Schedule note-off on a detached thread so we don't block the scheduler
            let conn2 = Arc::clone(&conn);
            let note_off_at = note.note_off_at_ns;
            let pitch = note.pitch;
            let channel = note.channel;
            thread::spawn(move || {
                spin_until(note_off_at);
                let off_msg = [0x80 | (channel & 0x0F), pitch, 0];
                let _ = conn2.lock().unwrap().send(&off_msg);
            });
        }

        thread::sleep(Duration::from_millis(1));
    }
}

// ── Main ─────────────────────────────────────────────────────────────────────

fn port_by_query<P: Clone>(ports: &[P], names: &[String], query: &str) -> Option<P> {
    let q = query.to_lowercase();
    // substring match on name
    if let Some(i) = names.iter().position(|n| n.to_lowercase().contains(&q)) {
        return Some(ports[i].clone());
    }
    // integer index fallback
    if let Ok(i) = query.parse::<usize>() {
        if i < ports.len() {
            return Some(ports[i].clone());
        }
    }
    None
}

fn main() {
    let args: Vec<String> = std::env::args().collect();

    // Parse --input and --output flags; fall back to env vars, then defaults
    let input_query = flag_value(&args, "--input")
        .or_else(|| std::env::var("MIDI_INPUT").ok())
        .unwrap_or_else(|| "0".to_string());
    let output_query = flag_value(&args, "--output")
        .or_else(|| std::env::var("MIDI_OUTPUT").ok())
        .unwrap_or_else(|| "0".to_string());

    // ── MIDI Input ────────────────────────────────────────────────────────────
    let midi_in = MidiInput::new("groove_capture_in").expect("failed to create MIDI input");
    let in_ports: Vec<MidiInputPort> = midi_in.ports();
    let in_port_names: Vec<String> = in_ports
        .iter()
        .map(|p| midi_in.port_name(p).unwrap_or_default())
        .collect();

    eprintln!("[midi_capture] Available input ports:");
    for (i, n) in in_port_names.iter().enumerate() {
        eprintln!("  [{i}] {n}");
    }

    let in_port = port_by_query(&in_ports, &in_port_names, &input_query)
        .unwrap_or_else(|| {
            eprintln!("[midi_capture] WARN: input port '{input_query}' not found, using port 0");
            in_ports[0].clone()
        });
    eprintln!("[midi_capture] Opening input: {}", midi_in.port_name(&in_port).unwrap_or_default());

    // ── MIDI Output ───────────────────────────────────────────────────────────
    let midi_out = MidiOutput::new("groove_capture_out").expect("failed to create MIDI output");
    let out_ports: Vec<MidiOutputPort> = midi_out.ports();
    let out_port_names: Vec<String> = out_ports
        .iter()
        .map(|p| midi_out.port_name(p).unwrap_or_default())
        .collect();

    eprintln!("[midi_capture] Available output ports:");
    for (i, n) in out_port_names.iter().enumerate() {
        eprintln!("  [{i}] {n}");
    }

    let out_port = port_by_query(&out_ports, &out_port_names, &output_query)
        .unwrap_or_else(|| {
            eprintln!("[midi_capture] WARN: output port '{output_query}' not found, using port 0");
            out_ports[0].clone()
        });
    eprintln!("[midi_capture] Opening output: {}", midi_out.port_name(&out_port).unwrap_or_default());

    let conn_out = midi_out
        .connect(&out_port, "groove_output")
        .expect("failed to connect MIDI output");

    let conn_out = Arc::new(Mutex::new(conn_out));
    let queue: Arc<Mutex<Vec<ScheduledNote>>> = Arc::new(Mutex::new(Vec::new()));

    // Start output scheduler thread
    {
        let conn2 = Arc::clone(&conn_out);
        let q2 = Arc::clone(&queue);
        thread::spawn(move || output_scheduler(conn2, q2));
    }

    // ── MIDI Input callback ───────────────────────────────────────────────────
    let stdout = io::stdout();

    let _conn_in = midi_in
        .connect(
            &in_port,
            "groove_input",
            move |_stamp, message, _| {
                if message.len() < 3 {
                    return;
                }
                let status = message[0];
                let kind = match status & 0xF0 {
                    0x90 if message[2] > 0 => "note_on",
                    0x90 | 0x80 => "note_off",
                    _ => return,
                };
                let channel = status & 0x0F;
                let event = InEvent {
                    t: now_ns(),
                    kind,
                    pitch: message[1],
                    velocity: message[2],
                    channel,
                };
                let line = serde_json::to_string(&event).unwrap();
                let mut out = stdout.lock();
                let _ = writeln!(out, "{line}");
                let _ = out.flush();
            },
            (),
        )
        .expect("failed to connect MIDI input");

    eprintln!("[midi_capture] Running. Reading stdin for output commands...");

    // ── Stdin command reader ──────────────────────────────────────────────────
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) if !l.trim().is_empty() => l,
            _ => continue,
        };
        match serde_json::from_str::<OutCommand>(&line) {
            Ok(cmd) => {
                let note_off_ns = cmd.t + cmd.duration_ms * 1_000_000;
                queue.lock().unwrap().push(ScheduledNote {
                    fire_at_ns: cmd.t,
                    note_off_at_ns: note_off_ns,
                    pitch: cmd.pitch,
                    velocity: cmd.velocity,
                    channel: cmd.channel,
                });
            }
            Err(e) => {
                eprintln!("[midi_capture] bad command: {e}: {line}");
            }
        }
    }
}

fn flag_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
}
