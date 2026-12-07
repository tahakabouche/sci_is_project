#!/usr/bin/env python3
"""
Retrain the IMU gesture 1D-CNN from scratch on old + new data.

Expects CSVs in the logger.py format:
    session_id,gesture,trial_id,timestamp_ms,ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps
(each trial = 51 rows)

Usage:
    python train_cnn.py --data data/raw_old data/raw_new data/raw_mine
    python train_cnn.py --data data/raw_old data/raw_mine --test-sessions raw_mine/session_3
    python train_cnn.py --data data/raw_old data/raw_mine --aug 5 --out models_new

Outputs (in --out, default models_new/ so your old model is not overwritten):
    imu_gesture_cnn.keras, label_classes.npy, feature_mean.npy, feature_std.npy
"""
import argparse
import glob
import os
import random
from collections import Counter

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

FEATURES = ["ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps"]
WINDOW = 51
LABEL_MAP = {
    "tilt_left": "left",
    "tilt_right": "right",
    "tilt_up": "up",
    "tilt_down": "down",
}


# ----------------------------------------------------------------- data
def fix_length(w: np.ndarray) -> np.ndarray:
    """Truncate or edge-pad a (n, 6) window to exactly WINDOW rows."""
    if len(w) >= WINDOW:
        return w[:WINDOW]
    pad = np.repeat(w[-1:], WINDOW - len(w), axis=0)
    return np.concatenate([w, pad])


def load_windows(data_dirs):
    X, y, sessions = [], [], []
    for d in data_dirs:
        tag = os.path.basename(os.path.normpath(d))
        files = sorted(glob.glob(os.path.join(d, "*.csv")))
        if not files:
            print(f"[warn] no CSVs in {d}")
        for f in files:
            df = pd.read_csv(f)
            if "gesture" not in df.columns or not all(c in df.columns for c in FEATURES):
                print(f"[warn] skipping {f}: missing columns")
                continue
            if "session_id" not in df.columns:
                df["session_id"] = os.path.splitext(os.path.basename(f))[0]
            if "trial_id" not in df.columns:
                df["trial_id"] = df.groupby("gesture").cumcount() // WINDOW
            df["gesture"] = df["gesture"].astype(str).str.strip()
            for (sid, g, _), grp in df.groupby(["session_id", "gesture", "trial_id"], sort=False):
                X.append(fix_length(grp[FEATURES].to_numpy(dtype=np.float32)))
                y.append(LABEL_MAP.get(g, g))
                sessions.append(f"{tag}/{sid}")
    return np.stack(X), np.array(y), np.array(sessions)


def augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """x: (51, 6) in raw units. Amplitude scale + noise + small time shift."""
    x = x * rng.uniform(0.9, 1.1)
    x = x + rng.normal(0, 0.02, x.shape).astype(np.float32)
    return np.roll(x, rng.integers(-3, 4), axis=0)


# ---------------------------------------------------------------- model
def build_model(n_classes: int) -> tf.keras.Model:
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(WINDOW, len(FEATURES))),
        tf.keras.layers.Conv1D(32, 3, activation="relu"),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.Conv1D(64, 3, activation="relu"),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ])


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="folders with CSVs")
    ap.add_argument("--out", default="models_new")
    ap.add_argument("--test-sessions", nargs="*", default=[],
                    help="substring(s) of session names to hold out as test set")
    ap.add_argument("--aug", type=int, default=3, help="augmented copies per train window (0 = off)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-class-count", type=int, default=5,
                    help="drop classes with fewer windows than this (catches typo labels)")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    X, y_str, sessions = load_windows(args.data)
    print(f"\nLoaded {len(X)} windows, shape {X.shape}")
    counts = Counter(y_str.tolist())
    rare = sorted(c for c, n in counts.items() if n < args.min_class_count)
    for c in rare:
        where = sorted(set(map(str, sessions[y_str == c])))
        print(f"[warn] dropping class '{c}' ({counts[c]} windows, in {where}) - likely a typo label")
    if rare:
        keep = ~np.isin(y_str, rare)
        X, y_str, sessions = X[keep], y_str[keep], sessions[keep]

    print("Sessions:", sorted(set(map(str, sessions))))
    print("Class counts:", {str(k): int(v) for k, v in zip(*np.unique(y_str, return_counts=True))})

    le = LabelEncoder()
    y = le.fit_transform(y_str)
    n_classes = len(le.classes_)

    # ---- split: held-out sessions if given, else stratified random
    if args.test_sessions:
        test_mask = np.array([any(t in s for t in args.test_sessions) for s in sessions])
        if not test_mask.any():
            raise SystemExit("No windows matched --test-sessions")
        X_test, y_test = X[test_mask], y[test_mask]
        X_rest, y_rest = X[~test_mask], y[~test_mask]
        print(f"Held out {len(X_test)} windows from sessions matching {args.test_sessions}")
    else:
        X_rest, X_test, y_rest, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=args.seed)
        print("[note] random split -> accuracy may be optimistic; use --test-sessions for an honest estimate")

    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=0.15, stratify=y_rest, random_state=args.seed)

    # ---- augment train only (raw units, before normalization)
    if args.aug > 0:
        aug_X = [augment(x, rng) for x in X_train for _ in range(args.aug)]
        aug_y = np.repeat(y_train, args.aug)
        X_train = np.concatenate([X_train, np.stack(aug_X)])
        y_train = np.concatenate([y_train, aug_y])
        print(f"Train windows after augmentation: {len(X_train)}")

    # ---- normalization stats from TRAIN only (per-axis, shape (6,))
    mean = X_train.mean(axis=(0, 1))
    std = X_train.std(axis=(0, 1)) + 1e-8
    norm = lambda a: ((a - mean) / std).astype(np.float32)
    X_train, X_val, X_test = norm(X_train), norm(X_val), norm(X_test)

    # ---- train
    cw = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    model = build_model(n_classes)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch,
        class_weight=dict(enumerate(cw)),
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True)],
        verbose=2,
    )

    # ---- evaluate
    pred = model.predict(X_test, verbose=0).argmax(axis=1)
    print("\nTest accuracy:", (pred == y_test).mean())
    labels = np.arange(n_classes)
    print(classification_report(y_test, pred, labels=labels, target_names=le.classes_, zero_division=0))
    print("Confusion matrix (rows=true, cols=pred):")
    print(le.classes_)
    print(confusion_matrix(y_test, pred, labels=labels))

    # ---- export
    os.makedirs(args.out, exist_ok=True)
    model.save(os.path.join(args.out, "imu_gesture_cnn.keras"))
    np.save(os.path.join(args.out, "label_classes.npy"), le.classes_)
    np.save(os.path.join(args.out, "feature_mean.npy"), mean)
    np.save(os.path.join(args.out, "feature_std.npy"), std)
    print(f"\nSaved model + label/mean/std files to {args.out}/")


if __name__ == "__main__":
    main()