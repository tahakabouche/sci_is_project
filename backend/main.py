"""
Backend for the Smart Cube game.

The cube sends motion data over WiFi. This program turns that data into
gestures, checks them against the game's target sequence, tells the web page
what happened, and logs every captured gesture for later analysis/retraining.

Run it from the backend/ folder (model files are found relative to it):
    uv run uvicorn main:app --port 8000
"""
import asyncio, csv, json, random, socket, threading, time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# Port the cube connects to. The ESP32 firmware uses the same value.
TCP_PORT = 8888

# Folder that holds the trained CNN and its helper files.
M = Path("models_new")

# The CNN expects 51 samples per gesture. PRE keeps 8 samples from just before
# the movement started, because that is how the model was trained.
W, PRE = 51, 8

# Motion thresholds in deg/s (how fast the cube is turning).
# A gesture starts when the smoothed spin passes GATE_ON. After it is read,
# the cube must stay below GATE_OFF for SETTLE seconds before a new gesture
# can be detected. This stops one movement from counting twice.
GATE_ON, GATE_OFF, SETTLE = 80.0, 25.0, 0.4      # dps, dps, seconds

# Minimum confidence the CNN needs to output before we accept each game gesture.
CONF = {"left": 0.80, "right": 0.80, "up": 0.80, "down": 0.80, "shake": 0.70}

# Map model class names to the actions the game uses.
LABEL = {"left": "LEFT", "right": "RIGHT", "up": "UP", "down": "DOWN", "shake": "SHAKE"}
GAME_ACTIONS = list(LABEL.values())      # rounds draw from all five actions

# Ask the cube to recalibrate every time it connects.
CALIBRATE_ON_CONNECT = True

# Where the live-game captures are saved (one CSV per backend run).
LIVE_DIR = Path("data/live_game_data")

# ---------------------------------------------------------------------------
# CNN model
# The model is trained by train_cnn.py. For one gesture window it returns a
# probability for each class: left, right, up, down, shake, still.
# ---------------------------------------------------------------------------

model = tf.keras.models.load_model(M / "imu_gesture_cnn.keras")
# Mean and standard deviation from training. New samples must be scaled the
# same way before the model can understand them.
mean, std = np.load(M / "feature_mean.npy"), np.load(M / "feature_std.npy")
# Training labels look like "tilt_left"; the game uses "left".
RAW = [str(c) for c in np.load(M / "label_classes.npy", allow_pickle=True)]   # e.g. tilt_left
NAMES = [c.replace("tilt_", "").lower() for c in RAW]
IDX = {n: i for i, n in enumerate(NAMES)}        # class name -> position in the probabilities

print("classes:", NAMES, "| mean/std shape:", mean.shape)

def predict(win: np.ndarray) -> np.ndarray:      # (51, 6) in g / dps -> (n_classes,)
    """Ask the CNN which gesture a 51-sample window is."""
    x = ((win - mean) / (std + 1e-8))[None].astype(np.float32)
    return model(x, training=False).numpy()[0]

# ---------------------------------------------------------------------------
# Live-game data log (for analytics and retraining)
# Every captured window is saved as 51 rows. The first 10 columns match the
# format written by logger.py. The extra columns describe what the model said
# and what the game was asking for at that moment:
#   gesture        the model's top class (e.g. tilt_left)  -- a PREDICTION, not ground truth
#   decision       "event" (accepted by the game) or "reject"
#   pred_conf      confidence of the top class
#   target         the action the game was waiting for ("" if no round is active)
#   target_conf    the model's probability for the TARGET class, even if it lost
#   matches_target 1 if the top class equals the target, 0 if not, "" without a target
#   round_id/step  which round, and which step of the sequence (1-based)
#   p_<class>      the model's probability for every class
# ---------------------------------------------------------------------------

SESSION = datetime.now().strftime("live_%Y%m%d_%H%M%S")
LIVE_HEADER = ["session_id", "gesture", "trial_id", "timestamp_ms",
               "ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps",
               "decision", "pred_conf", "target", "target_conf", "matches_target",
               "round_id", "step", *[f"p_{c}" for c in RAW]]

class LiveLog:
    def __init__(self):
        LIVE_DIR.mkdir(parents=True, exist_ok=True)
        self.f = open(LIVE_DIR / f"{SESSION}.csv", "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(LIVE_HEADER)
        self.n = 0                               # number of captures saved so far

    def save(self, win, gesture, probs, conf, decision, target, round_id, step):
        """win: list of (timestamp_ms, 6-vector), 51 entries."""
        self.n += 1
        if target and target.lower() in IDX:
            target_conf = f"{probs[IDX[target.lower()]]:.4f}"
            matches = int(gesture.replace("tilt_", "").lower() == target.lower())
        else:
            target_conf, matches = "", ""
        extra = [decision, f"{conf:.4f}", target, target_conf, matches, round_id, step,
                 *[f"{p:.4f}" for p in probs]]
        for t, v in win:
            self.w.writerow([SESSION, gesture, self.n, t, *[f"{x:.4f}" for x in v], *extra])
        self.f.flush()

live: LiveLog | None = None                      # created by the cube thread

# ---------------------------------------------------------------------------
# Game logic
# A round is a target sequence, for example LEFT, SHAKE, RIGHT. The child
# copies it with the cube. This class stores the sequence and how far the
# child has got.
# ---------------------------------------------------------------------------

class Game:
    def __init__(self):
        self.target, self.progress, self.round_id = [], 0, 0

    def new_round(self, n: int):
        """Create a new random sequence of n actions."""
        self.target = [random.choice(GAME_ACTIONS) for _ in range(n)]
        self.progress = 0
        self.round_id += 1
        return {"type": "round", "target": self.target}

    def current_target(self) -> str:
        """The action the game is waiting for right now, or "" if no round is active."""
        return self.target[self.progress] if self.progress < len(self.target) else ""

    def on_event(self, label: str):
        """Check one recognized gesture against the next action in the sequence."""
        if not self.target or self.progress >= len(self.target):
            return None                                   # no active round
        if label == self.target[self.progress]:
            # Correct action: move to the next step (or finish the round).
            self.progress += 1
            done = self.progress == len(self.target)
            return {"type": "feedback", "ok": True, "progress": self.progress, "done": done,
                    "msg": "Well done!" if done else f"Next: {self.target[self.progress]}"}
        # Wrong action: no progress, remind the child what to do next.
        return {"type": "feedback", "ok": False, "progress": self.progress,
                "msg": f"Try again: {self.target[self.progress]}"}

    def finished(self):
        """Called when the child presses Finished: report the first missing action, or success."""
        if self.target and self.progress < len(self.target):
            return {"type": "feedback", "ok": False, "missing": True, "progress": self.progress,
                    "msg": f"One action is missing: {self.target[self.progress]}"}
        return {"type": "feedback", "ok": True, "done": True, "progress": self.progress, "msg": "Well done!"}

game = Game()

# ---------------------------------------------------------------------------
# WebSocket connection to the web page
# The page receives game events (new round, gesture results, feedback) and
# sends commands ("new", "finished"). The cube runs in a separate thread, so
# emit() hands its messages over to the main asyncio loop.
# ---------------------------------------------------------------------------

clients: set[WebSocket] = set()                    # open web pages
loop: asyncio.AbstractEventLoop | None = None      # main asyncio loop, saved at startup

async def broadcast(msg: dict):
    """Send one JSON message to every connected web page."""
    data = json.dumps(msg)
    for ws in list(clients):
        try:
            await ws.send_text(data)
        except Exception:
            clients.discard(ws)                  # page closed, stop tracking it

def emit(msg: dict):                              # callable from the reader thread
    """Send a message to the web pages from the cube thread."""
    asyncio.run_coroutine_threadsafe(broadcast(msg), loop)

async def handle_event(label: str, conf: float):  # runs on the event loop
    """Report an accepted gesture to the page, then apply it to the game."""
    await broadcast({"type": "event", "label": label, "conf": conf})
    fb = game.on_event(label)
    if fb:
        await broadcast(fb)

# ---------------------------------------------------------------------------
# Cube connection and gesture detection
# This runs in a background thread. It accepts the cube's TCP connection,
# reads motion samples, decides when a gesture happened, and sends the result
# to the web page. link["up"] tells /health whether the cube is connected.
# ---------------------------------------------------------------------------

link = {"up": False}

def run_session(s: socket.socket, raw):
    """Handle one cube connection: calibrate it, then read samples and detect gestures."""
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)   # send small packets right away
    s.settimeout(3)                              # no data for 3 s -> treat as link lost
    f = s.makefile("rb")

    # Ask the cube to calibrate first, so its readings start from a known state.
    # The cube replies with "# CALIBRATION_DONE" when it is ready.
    if CALIBRATE_ON_CONNECT:
        s.settimeout(10)                             # calibration takes about 4.5 s with no data
        s.sendall(b"calibrate\n")
        while True:
            line = f.readline()
            if not line:
                raise ConnectionError("cube closed the connection")
            if b"CALIBRATION_DONE" in line:
                break
        s.settimeout(3)

    # Tell the cube to start streaming samples.
    s.sendall(b"start\n")
    link["up"] = True

    # Gesture detection state:
    # pre   = last few idle samples as (timestamp, values), kept so a window
    #         starts just before the movement
    # cap   = samples of the gesture being collected, same (timestamp, values) form
    # state = what the detector is doing: idle, capture or settle
    # ema   = smoothed turning speed (deg/s), used to tell movement from stillness
    # quiet = when the cube became quiet during settle
    # k     = sample counter, used to update the page only every few samples
    pre, cap, state, ema, quiet, k = deque(maxlen=PRE), [], "idle", 0.0, None, 0
    try:
        while True:
            # Read one CSV line from the cube.
            line = f.readline()
            if not line:
                raise ConnectionError("cube closed the connection")
            try:
                t, *v = map(float, line.decode().strip().split(","))
            except ValueError:                   # header, '#' messages, partial lines
                continue
            if len(v) != 6:
                continue
            v = np.array(v, np.float32)

            # Update the smoothed spin speed.
            ema = 0.5 * ema + 0.5 * float(np.linalg.norm(v[3:]))
            now = time.time()
            k += 1
            if k % 5 == 0:                           # send about 10 updates per second to the page
                emit({"type": "gyro", "g": ema, "state": state})

            # Gesture detection has three phases:
            # idle    -> wait for movement, remember recent samples
            # capture -> collect 51 samples, then ask the CNN what the gesture is
            # settle  -> wait until the cube is still again, then go back to idle
            if state == "idle":
                pre.append((t, v))
                if ema > GATE_ON:                    # movement started
                    cap, state = list(pre), "capture"
            elif state == "capture":
                cap.append((t, v))
                if len(cap) >= W:
                    # One full window is ready: classify it.
                    win = cap[:W]
                    probs = predict(np.array([x[1] for x in win]))
                    i = int(probs.argmax()); name = NAMES[i]; conf = float(probs[i])
                    accepted = name in LABEL and conf >= CONF[name]

                    # Log the window with the model's output and what the game expected.
                    # This is read BEFORE the event is applied, so it is the action
                    # the child was actually asked to do.
                    target = game.current_target()
                    live.save(win, RAW[i], probs, conf,
                              "event" if accepted else "reject",
                              target, game.round_id if target else "",
                              game.progress + 1 if target else "")

                    emit({"type": "probs", "p": dict(zip(NAMES, map(float, probs)))})
                    if accepted:
                        # Confident game gesture: send to the game.
                        asyncio.run_coroutine_threadsafe(handle_event(LABEL[name], conf), loop)
                    else:
                        # Not a game action, or not confident enough.
                        emit({"type": "reject", "label": name, "conf": conf})
                    state, quiet = "settle", None
            elif state == "settle":
                if ema < GATE_OFF:
                    quiet = quiet or now
                    if now - quiet > SETTLE:         # still for long enough
                        state = "idle"; pre.clear()
                else:
                    quiet = None
    finally:
        link["up"] = False
        s.close()

def reader():
    """Background thread: wait for the cube and handle its connection."""
    global live
    live = LiveLog()                             # one live-game file per backend run
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", TCP_PORT))
    srv.listen(1)
    print(f"waiting for the cube on port {TCP_PORT}...")
    while True:
        conn, addr = srv.accept()
        print("cube connected from", addr)
        try:
            run_session(conn)
        except OSError as e:                     # timeout, reset, EOF -> wait for the next connection
            print("cube link lost:", e)

# ---------------------------------------------------------------------------
# FastAPI app
# Starts the cube thread and serves the health check and the WebSocket used
# by the Next.js frontend.
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global loop
    loop = asyncio.get_running_loop()
    threading.Thread(target=reader, daemon=True).start()   # cube thread stops with the server
    yield

app = FastAPI(lifespan=lifespan)

@app.get("/health")
def health():
    """Small status page: model classes, open pages, cube link, and saved captures."""
    return {"ok": True, "classes": NAMES, "clients": len(clients), "cube": link["up"],
            "logged_captures": live.n if live else 0}

@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    clients.add(ws)
    try:
        while True:
            # Commands from the page: {"cmd": "new"} or {"cmd": "finished"}.
            cmd = json.loads(await ws.receive_text()).get("cmd")
            if cmd == "new":
                await broadcast(game.new_round(random.randint(3, 5)))
            elif cmd == "finished":
                await broadcast(game.finished())
    except WebSocketDisconnect:
        pass
    finally:
        clients.discard(ws)