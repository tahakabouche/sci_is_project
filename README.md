# Smart Cube: Gesture-Sequence Game

An interactive game for learning sequences. A child holds a cube, sees a short target sequence on screen (for example **LEFT → RIGHT → SHAKE**), reproduces it with the cube, and presses **Finished**. A 1D-CNN recognizes each gesture from the cube's motion sensor and the game gives gentle feedback.

Course project for *Intelligent Systems* (L3 Computer Science, University of Constantine 2 – Abdelhamid Mehri, 2026/2027, Dr. NECIBI Khaled).

> The system evaluates gesture recognition, sequence checking and false prompts. It does **not** diagnose attention, intelligence or developmental conditions.

---

## How it works

```mermaid
flowchart LR
    A["Cube<br/>ESP32 + MPU6050"] -- "WiFi / TCP :8888<br/>CSV lines @ 50 Hz" --> B["FastAPI backend<br/>gesture detection · 1D-CNN · game logic"]
    B -- "WebSocket /ws<br/>JSON events" --> C["Next.js frontend<br/>game UI + debug panel"]
    C -- "new / finished" --> B
    B --> D[("raw_*.csv<br/>raw sensor log")]
```

1. The **cube** streams 6-axis motion samples (accelerometer + gyroscope) over WiFi.
2. The **backend** detects when a gesture starts, captures a 51-sample window, classifies it with the CNN, and feeds the result into the game's sequence checker.
3. The **frontend** shows the target sequence, progress and feedback, and a small debug panel with the model's output.

### Game rules

- A round is a random sequence of 3 to 5 actions from `LEFT`, `RIGHT`, `SHAKE`.
- Correct action: the step turns green and the rabbit moves toward the carrot.
- Wrong action: "Try again: X" and no progress.
- A missing action is reported **only after the player presses Finished** ("One action is missing: X").

---

## Repository layout

```
.
├── firmware/
│   ├── esp32_wifi_connection/
│   │   └── esp32_wifi_connection.ino   # current firmware: WiFi, TCP client, streams samples
│   └── older_firmware/
│       └── imu_remote.ino              # original serial-based firmware (from the reference repo)
├── backend/                            # Python project (uv)
│   ├── main.py                         # FastAPI app: TCP server + inference + game + WebSocket
│   ├── logger.py                       # data collection tool (labeled trials -> CSV)
│   ├── train_cnn.py                    # CNN training script
│   ├── models/                         # original CNN used by the game (+ MLP baseline)
│   ├── models_new/                     # CNN retrained on our own data
│   ├── data/raw_mine/                  # our recorded sessions (s1.csv, s2.csv, ...)
│   ├── data/raw_new/                   # original dataset from the reference repo (one CSV per gesture)
│   ├── pyproject.toml, uv.lock         # dependencies
│   └── src/backend/                    # uv package scaffold
├── frontend/                           # Next.js app (app/page.tsx, app/useCube.ts)
└── server.py                           # legacy lab-starter logger (see "Legacy files")
```

### Models

| Folder | Contents | Notes |
|---|---|---|
| `backend/models/` | `imu_gesture_cnn.keras`, `feature_mean.npy`, `feature_std.npy`, `label_classes.npy`, `imu_gesture_mlp.pkl` | Original model from the reference repo, **used by the game**. The `.pkl` is an MLP baseline. |
| `backend/models_new/` | same files, without the MLP | CNN retrained on our own data. In live tests it performed worse than the original, so it is not used by default. |

The game loads the model folder set by `M = Path("models")` at the top of `main.py`. Change it to `Path("models_new")` to test the retrained model.

---

## Hardware

| Part | Notes |
|---|---|
| ESP32-WROOM board | reads the sensor, streams over WiFi |
| MPU6050 (GY-521) | ±2 g, ±250 °/s, sampled at about 50 Hz |
| Li-Po battery + TP4056 charger | portable power |
| Cube enclosure | mark the **front** and **top** faces and keep the sensor orientation fixed |

**Wiring (I²C):** `VCC → 3V3`, `GND → GND`, `SDA → GPIO21`, `SCL → GPIO22`.

> **Orientation matters.** The model learned LEFT/RIGHT from a specific sensor axis layout. If the sensor faces a different direction than during data collection and calibration, LEFT and RIGHT can swap or fail. Mount the sensor consistently and keep it the same across all sessions.

---

## Quick start

You need the PC and the ESP32 on the **same 2.4 GHz WiFi network**.

### 1. Flash the firmware

Open `firmware/esp32_wifi_connection/esp32_wifi_connection.ino` in the Arduino IDE (ESP32 board package and the `MPU6050` library installed) and edit the top of the file:

```cpp
const char* WIFI_SSID    = "YOUR_SSID";
const char* WIFI_PASS    = "YOUR_PASSWORD";
const char* BACKEND_HOST = "192.168.1.50";   // IP of the PC running the backend
const uint16_t BACKEND_PORT = 8888;
```

Find the PC's IP with `ipconfig` (Windows) or `ifconfig` (macOS/Linux). Flash the board. Do not commit real WiFi credentials.

**Power the cube on while it is flat and still.** The firmware calibrates the sensor bias at boot, and calibrating while it is moving gives wrong values.

### 2. Run the backend

```bash
cd backend
uv sync
uv run uvicorn main:app --port 8000
```

Run it from `backend/`, because the model path is relative to the working directory. Do **not** use `--reload`: it would restart the TCP listener thread.

Open `http://localhost:8000/health` to check the backend: it lists the model's classes and `"cube": true` once the ESP32 is connected.

### 3. Run the frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000`, press **New round**, and play.

---

## Components

### Firmware (`firmware/esp32_wifi_connection/`)

- Connects to WiFi, calibrates at boot, then connects to the backend as a **TCP client** and keeps retrying every 2 s.
- Streams one line per sample at 50 Hz, only after it receives `start`.
- Disables Nagle's algorithm and WiFi sleep to keep latency low.

### Backend (`backend/main.py`)

A single FastAPI app with three jobs:

| Part | What it does |
|---|---|
| TCP server (thread) | listens on `0.0.0.0:8888`, accepts the cube, reads samples, runs gesture detection and inference |
| Game | holds the target sequence and progress, produces feedback |
| WebSocket `/ws` | broadcasts events to the UI and receives `new` / `finished` commands |

#### Gesture detection

The CNN was trained on windows that start when a gesture starts, so the backend mimics that instead of classifying a continuous sliding window:

```
idle      ── smoothed gyro magnitude > GATE_ON ──▶  capture (51 samples, starting 8 samples before onset)
capture   ── 51 samples collected ──▶  run the CNN once, emit event or reject  ──▶  settle
settle    ── gyro < GATE_OFF for SETTLE seconds ──▶  idle
```

The CNN outputs probabilities for 6 classes (`left, right, up, down, shake, still`). The game uses only `left`, `right` and `shake`:

- If the top class is one of those three **and** its confidence passes the threshold, it becomes a gesture **event** and is passed to the game.
- Anything else (`up`, `down`, `still`, or low confidence) is a **reject** and is counted in the debug panel.

#### Tunable settings (top of `main.py`)

| Setting | Default | Meaning |
|---|---|---|
| `W` | 51 | window length (must match the model) |
| `PRE` | 8 | samples kept from before the onset |
| `GATE_ON` / `GATE_OFF` | 80 / 25 °/s | start and end thresholds on smoothed gyro magnitude |
| `SETTLE` | 0.4 s | quiet time required before re-arming |
| `CONF` | 0.80 / 0.80 / 0.70 | confidence threshold for left / right / shake |
| `TCP_PORT` | 8888 | port the cube connects to |

Tune `GATE_ON` and `CONF` by watching the debug panel while doing each gesture and while handling the cube normally.

#### Outputs

Every run writes `raw_<timestamp>.csv` (in the working directory) with the raw samples.

### Frontend (`frontend/`)

- `app/useCube.ts`: WebSocket hook (auto-reconnects) holding the game and debug state.
- `app/page.tsx`: the UI, with target cards, rabbit-and-carrot progress track, feedback bubble, **New round** and **Finished** buttons, and a collapsible debug panel.

The debug panel shows the 6-class probabilities, the live gyro value and capture phase, the last event and last reject, and counters for **mismatches**, **rejects** and **false prompts** (events fired when no round is active). These counters are used for the evaluation report.

---

## Communication protocol

### Cube to backend (TCP, port 8888)

One CSV line per sample:

```
timestamp_ms,ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps
```

Units are g and °/s. The backend ignores the header and any line starting with `#` (status messages such as `# CALIBRATION_DONE`).

Backend to cube commands (newline-terminated): `start`, `stop`, `calibrate`.

### Backend to frontend (WebSocket `/ws`, JSON)

| `type` | Payload | Meaning |
|---|---|---|
| `round` | `target: string[]` | new sequence |
| `gyro` | `g`, `state` | live motion value and phase (`idle` / `capture` / `settle`) |
| `probs` | `p: {class: prob}` | CNN output after each capture |
| `event` | `label`, `conf` | accepted gesture |
| `reject` | `label`, `conf` | filtered motion |
| `feedback` | `msg`, `ok`, `progress`, `done?`, `missing?` | game result |

Frontend to backend: `{"cmd": "new"}` and `{"cmd": "finished"}`.

---

## Data collection and training

`backend/logger.py` records labeled trials (51 rows each) from the cube into one CSV per session in `backend/data/raw_mine/`, in the format `train_cnn.py` expects.

```bash
cd backend
uv run python logger.py                        # waits for the cube on TCP 8888
uv run python logger.py --out-dir data/raw_mine
```

At the prompt type a label with an optional count, for example `tilt_left 10`. Shortcuts: `l`, `r`, `u`, `d`, `s` (shake), `n` (still). After each trial press Enter to keep it or `d` to discard it. Use a **new session ID for each sitting**.

> **Only one program can listen on port 8888.** Stop the game backend before running `logger.py`, and the other way around.

Training: `backend/train_cnn.py` (see the script header for its options).

Collection protocol from the lab (summary): 12 children (preferably aged 7 to 9), two visits at least 24 h apart, 10 isolated attempts per gesture per visit, 2 minutes of ordinary handling, and 12 sequences of 3 to 5 actions. Keep participants in separate train, validation and test partitions, and use anonymous IDs.

---

## Legacy files

- `server.py` (repo root): the lab starter's standalone TCP logger (port 5000, 9-field CSV format in m/s² and rad/s). It is **not compatible** with the current firmware, which uses port 8888 and the 7-field format in g and °/s. Use `backend/logger.py` instead.
- `firmware/older_firmware/imu_remote.ino`: the original firmware that streams over USB serial. It does not work with the WiFi backend.

---

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `/health` shows `"cube": false` | Check `BACKEND_HOST` in the firmware, that both devices are on the same network, and that Windows Firewall allows `python.exe` on **Private** networks (or add an inbound rule for TCP 8888). |
| Works on home WiFi, not on campus WiFi | Many campus networks isolate devices (client isolation). Use a phone or laptop hotspot. |
| PC's IP changed | Update `BACKEND_HOST` and reflash, or give the PC a fixed IP (DHCP reservation in the router). |
| Port 8888 already in use | The logger or another backend instance is running. |
| LEFT and RIGHT are swapped, or "right" is never recognized | The sensor orientation differs from the training and calibration setup. Check which way the MPU6050 faces and restart the backend and frontend. |
| Predictions look random | Cube was moving during boot calibration, or the sensor range, units or sample rate differ from training (±2 g, ±250 °/s, about 50 Hz). Reset the cube while it is flat and still. |
| Gestures never trigger | `GATE_ON` is too high for gentle tilts. Check the live gyro value in the debug panel. |
| Handling triggers false prompts | Raise `GATE_ON` and the `CONF` thresholds. |

---

## Credits

The gesture model, dataset and original firmware are adapted from [Jordan122401/imu-gesture-smart-remote](https://github.com/Jordan122401/imu-gesture-smart-remote) (ESP32 + MPU6050, 1D-CNN). The game, WiFi link, backend and UI were built for this lab.
