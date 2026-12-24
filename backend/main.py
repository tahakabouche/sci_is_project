import asyncio, csv, json, random, threading, time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import serial
import tensorflow as tf
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import asyncio, csv, json, random, socket, threading, time

# ---------- config (tune) ----------
TCP_PORT = 8888
M = Path("models_new")
W, PRE = 51, 8
GATE_ON, GATE_OFF, SETTLE = 80.0, 25.0, 0.4      # dps, dps, seconds
CONF = {"left": 0.80, "right": 0.80, "shake": 0.70}
LABEL = {"left": "LEFT", "right": "RIGHT", "shake": "SHAKE"}   # up/down/still -> reject
GAME_ACTIONS = ["LEFT", "RIGHT", "SHAKE"]
CALIBRATE_ON_CONNECT = True 
# ---------- model ----------
model = tf.keras.models.load_model(M / "imu_gesture_cnn.keras")
mean, std = np.load(M / "feature_mean.npy"), np.load(M / "feature_std.npy")
NAMES = [str(c).replace("tilt_", "").lower() for c in np.load(M / "label_classes.npy", allow_pickle=True)]
print("classes:", NAMES, "| mean/std shape:", mean.shape)

def predict(win: np.ndarray) -> np.ndarray:      # (51, 6) in g / dps -> (n_classes,)
    x = ((win - mean) / (std + 1e-8))[None].astype(np.float32)
    return model(x, training=False).numpy()[0]

# ---------- game ----------
class Game:
    def __init__(self):
        self.target, self.progress = [], 0

    def new_round(self, n: int):
        self.target = [random.choice(GAME_ACTIONS) for _ in range(n)]
        self.progress = 0
        return {"type": "round", "target": self.target}

    def on_event(self, label: str):
        if not self.target or self.progress >= len(self.target):
            return None                                   # no active round
        if label == self.target[self.progress]:
            self.progress += 1
            done = self.progress == len(self.target)
            return {"type": "feedback", "ok": True, "progress": self.progress, "done": done,
                    "msg": "Well done!" if done else f"Next: {self.target[self.progress]}"}
        return {"type": "feedback", "ok": False, "progress": self.progress,
                "msg": f"Try again: {self.target[self.progress]}"}

    def finished(self):
        if self.target and self.progress < len(self.target):
            return {"type": "feedback", "ok": False, "missing": True, "progress": self.progress,
                    "msg": f"One action is missing: {self.target[self.progress]}"}
        return {"type": "feedback", "ok": True, "done": True, "progress": self.progress, "msg": "Well done!"}

game = Game()

# ---------- websocket hub ----------
clients: set[WebSocket] = set()
loop: asyncio.AbstractEventLoop | None = None

async def broadcast(msg: dict):
    data = json.dumps(msg)
    for ws in list(clients):
        try:
            await ws.send_text(data)
        except Exception:
            clients.discard(ws)

def emit(msg: dict):                              # callable from the reader thread
    asyncio.run_coroutine_threadsafe(broadcast(msg), loop)

async def handle_event(label: str, conf: float):  # runs on the event loop
    await broadcast({"type": "event", "label": label, "conf": conf})
    fb = game.on_event(label)
    if fb:
        await broadcast(fb)

# ---------- serial + inference thread ----------
link = {"up": False}

def run_session(s: socket.socket, raw):
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    s.settimeout(3)                              # no data for 3 s -> treat as link lost
    f = s.makefile("rb")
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
    s.sendall(b"start\n")
    link["up"] = True
    pre, cap, state, ema, quiet, k = deque(maxlen=PRE), [], "idle", 0.0, None, 0
    try:
        while True:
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
            raw.writerow([t, *v])
            ema = 0.5 * ema + 0.5 * float(np.linalg.norm(v[3:]))
            now = time.time()
            k += 1
            if k % 5 == 0:
                emit({"type": "gyro", "g": ema, "state": state})

            if state == "idle":
                pre.append(v)
                if ema > GATE_ON:
                    cap, state = list(pre), "capture"
            elif state == "capture":
                cap.append(v)
                if len(cap) >= W:
                    probs = predict(np.array(cap[:W]))
                    i = int(probs.argmax()); name = NAMES[i]; conf = float(probs[i])
                    emit({"type": "probs", "p": dict(zip(NAMES, map(float, probs)))})
                    if name in LABEL and conf >= CONF[name]:
                        asyncio.run_coroutine_threadsafe(handle_event(LABEL[name], conf), loop)
                    else:
                        emit({"type": "reject", "label": name, "conf": conf})
                    state, quiet = "settle", None
            elif state == "settle":
                if ema < GATE_OFF:
                    quiet = quiet or now
                    if now - quiet > SETTLE:
                        state = "idle"; pre.clear()
                else:
                    quiet = None
    finally:
        link["up"] = False
        s.close()

def reader():
    raw = csv.writer(open(f"raw_{int(time.time())}.csv", "w", newline=""))
    raw.writerow(["t", "ax", "ay", "az", "gx", "gy", "gz"])
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", TCP_PORT))
    srv.listen(1)
    print(f"waiting for the cube on port {TCP_PORT}...")
    while True:
        conn, addr = srv.accept()
        print("cube connected from", addr)
        try:
            run_session(conn, raw)
        except OSError as e:                     # timeout, reset, EOF -> wait for the next connection
            print("cube link lost:", e)
# ---------- FastAPI app ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    global loop
    loop = asyncio.get_running_loop()
    threading.Thread(target=reader, daemon=True).start()
    yield

app = FastAPI(lifespan=lifespan)

@app.get("/health")
def health():
    return {"ok": True, "classes": NAMES, "clients": len(clients), "cube": link["up"]}

@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    clients.add(ws)
    try:
        while True:
            cmd = json.loads(await ws.receive_text()).get("cmd")
            if cmd == "new":
                await broadcast(game.new_round(random.randint(3, 5)))
            elif cmd == "finished":
                await broadcast(game.finished())
    except WebSocketDisconnect:
        pass
    finally:
        clients.discard(ws)