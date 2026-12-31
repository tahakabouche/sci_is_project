#!/usr/bin/env python3
"""
logger.py - collect labeled gesture data from the cube.

The saved trials are the examples train_cnn.py uses to train the gesture model.
One file per session:  <out-dir>/<session_id>.csv
Each trial = exactly 51 rows of 6-axis IMU data.

Usage:
    python logger.py --tcp-port 8222 (default=8888)
    python logger.py --tcp-port 8222 --out-dir data/raw_mine

At the gesture prompt type a label, optionally followed by a count:
    tilt_left        -> record 1 trial
    tilt_left 10     -> record 10 trials in a row
Shortcuts: l=tilt_left r=tilt_right u=tilt_up d=tilt_down s=shake n=still
After each trial: Enter = keep, d = discard.
"""
import socket
import argparse
import csv
import os
import time
from collections import Counter
from datetime import datetime


BAUD_RATE = 115200                # only used by the old serial version, kept for reference
TARGET_ROWS = 51                  # samples per trial (same window length the model uses)
# Columns of a session file. train_cnn.py reads the gesture and the 6 sensor columns.
HEADER = ["session_id", "gesture", "trial_id", "timestamp_ms",
          "ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps"]

# Gesture classes the model can learn.
KNOWN = ["tilt_left", "tilt_right", "tilt_up", "tilt_down", "shake", "still"]
# Short names accepted at the prompt.
SHORTCUTS = {
    "l": "tilt_left", "r": "tilt_right", "u": "tilt_up", "d": "tilt_down",
    "s": "shake", "n": "still",
    "left": "tilt_left", "right": "tilt_right", "up": "tilt_up", "down": "tilt_down",
}

# ---------------------------------------------------------------------------
# Connection to the cube
# The cube connects to us over WiFi instead of USB. CubeLink gives the rest
# of the script the same read/write functions the old serial version used.
# ---------------------------------------------------------------------------

class CubeLink:
    """Drop-in for serial.Serial: waits for the ESP32 to connect over TCP."""
    def __init__(self, port=8888, timeout=1.0):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", port))
        srv.listen(1)
        print(f"Waiting for the cube on port {port}...")
        self.conn, addr = srv.accept()
        srv.close()                           # only one cube is needed
        self.conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.timeout = timeout
        self.conn.settimeout(timeout)
        self.buf = b""                        # leftover bytes from recv() between reads
        print("Cube connected from", addr[0])

    def readline(self):                      # b"" on timeout, like pyserial
        # Wait until a full line (ending in \n) has arrived.
        while b"\n" not in self.buf:
            try:
                chunk = self.conn.recv(4096)
            except (socket.timeout, BlockingIOError):
                return b""                   # keep partial data for the next call
            if not chunk:
                raise ConnectionError("cube disconnected")
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return line + b"\n"

    def reset_input_buffer(self):
        """Throw away old samples so the next trial starts clean."""
        self.buf = b""
        self.conn.settimeout(0)              # read without waiting
        try:
            while self.conn.recv(65536):
                pass
        except (BlockingIOError, socket.timeout):
            pass
        finally:
            self.conn.settimeout(self.timeout)

    def write(self, data: bytes):
        self.conn.sendall(data)

    def close(self):
        self.conn.close()


# ---------------------------------------------------------------------------
# Talking to the cube
# ---------------------------------------------------------------------------

def calibrate(ser):
    """Ask the cube to recalibrate and wait for its DONE/FAILED reply."""
    ser.reset_input_buffer()
    ser.write(b"calibrate\n")
    deadline = time.time() + 10
    while time.time() < deadline:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if line:
            print(line)
        if "# CALIBRATION_DONE" in line or "# CALIBRATION_FAILED" in line:
            break
    else:
        print("Calibration response timed out.")
    time.sleep(0.2)
    ser.reset_input_buffer()


# ---------------------------------------------------------------------------
# Session files and recording
# ---------------------------------------------------------------------------

def read_existing(path):
    """Return (next_trial_id, has_phase_column, Counter of trials per gesture)."""
    # Needed when continuing an old session: trial IDs must not repeat.
    next_id, has_phase, seen = 1, False, set()
    try:
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            has_phase = "phase" in (reader.fieldnames or [])
            for row in reader:
                tid = (row.get("trial_id") or "").strip()
                if tid.isdigit():
                    next_id = max(next_id, int(tid) + 1)
                    # Each trial has 51 rows, so count every (gesture, trial_id) once.
                    seen.add((row.get("gesture"), int(tid)))
    except Exception as e:
        print("Warning: could not read existing file:", e)
    return next_id, has_phase, Counter(g for g, _ in seen)


def record_window(ser):
    """Record one trial: exactly TARGET_ROWS valid samples, or None if incomplete."""
    ser.reset_input_buffer()
    ser.write(b"start\n")                    # cube starts sending samples
    rows = []
    deadline = time.perf_counter() + 5  # 51 samples at ~50 Hz takes about 1 s
    while len(rows) < TARGET_ROWS and time.perf_counter() < deadline:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        # Skip empty reads, status messages ('#') and the header line.
        if not line or line.startswith("#") or line.startswith("timestamp_ms"):
            continue
        parts = line.split(",")
        if len(parts) != 7:
            continue
        try:
            [float(p) for p in parts]  # skip corrupted lines
        except ValueError:
            continue
        rows.append(parts)
    ser.write(b"stop\n")
    time.sleep(0.2)
    ser.reset_input_buffer()
    return rows if len(rows) == TARGET_ROWS else None


def parse_command(text):
    """Read a prompt like 'tilt_left 10' -> ('tilt_left', 10). Bad input gives (None, 0)."""
    parts = text.strip().lower().replace("-", "_").split()
    if not parts:
        return None, 0
    label = SHORTCUTS.get(parts[0], parts[0])
    count = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 1
    if label not in KNOWN:
        # Unknown name: ask first, so typos do not end up in the training data.
        ok = input(f"'{label}' is not one of {KNOWN}. Create a new class? (y/n): ").strip().lower()
        if ok != "y":
            return None, 0
    return label, max(count, 1)


# ---------------------------------------------------------------------------
# Main data collection loop
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tcp-port", type=int, default=8888)
    ap.add_argument("--out-dir", default="data/raw_mine")
    ap.add_argument("--countdown", type=int, default=2)
    args = ap.parse_args()

    # Session name is used in the file name and in every row.
    default_sid = datetime.now().strftime("s_%Y%m%d_%H%M")
    session_id = input(f"session_id [{default_sid}] (use a NEW id for each sitting): ").strip() or default_sid
    session_id = session_id.replace(" ", "_")

    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"{session_id}.csv")

    # Either continue an existing session file or start a new one with a header.
    trial_id, has_phase, counts = 1, False, Counter()
    if os.path.isfile(path):
        trial_id, has_phase, counts = read_existing(path)
        ok = input(f"{path} already exists ({sum(counts.values())} trials). Append? (y/n): ").strip().lower()
        if ok != "y":
            return
    else:
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(HEADER)


    ser = CubeLink(args.tcp_port)

    try:
        if input("Calibrate IMU (hold flat and still)? (Y/n): ").strip().lower() != "n":
            calibrate(ser)

        print(f"Saving to {path}, starting at trial_id = {trial_id}")
        while True:
            print("\nTrials this session:", dict(counts) or "none yet")
            cmd = input("Gesture [count] or 'q' to quit: ")
            if cmd.strip().lower() == "q":
                break
            label, count = parse_command(cmd)
            if label is None:
                continue

            # Record the requested number of trials one after another.
            for i in range(count):
                print(f"\n{label} {i + 1}/{count} | trial_id={trial_id}")
                # Countdown so the child knows when to do the gesture.
                for s in range(args.countdown, 0, -1):
                    print(f"  starting in {s}...")
                    time.sleep(1)
                print("  GO")
                rows = record_window(ser)
                if rows is None:
                    print("  Capture incomplete (serial stalled?). Trial discarded.")
                    continue
                if input("  Enter = keep, d = discard: ").strip().lower() == "d":
                    print("  Discarded.")
                    continue

                # Save the kept trial: 51 rows with the same session/gesture/trial_id.
                with open(path, "a", newline="") as f:
                    w = csv.writer(f)
                    for r in rows:
                        out = [session_id, label, trial_id]
                        if has_phase:            # keep old files' column layout when appending
                            out.append("")
                        w.writerow(out + r)
                counts[label] += 1
                trial_id += 1
                print("  Saved.")
    except ConnectionError as e:
        print("\nCube link lost:", e)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        ser.close()
        print("Serial connection closed. Trials per gesture:", dict(counts))


if __name__ == "__main__":
    main()
