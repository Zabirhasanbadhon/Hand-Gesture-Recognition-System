"""Dynamic gestures (Waving, Swipe Left/Right/Up/Down) from SEQUENCES of hand landmarks.

Data: put short video clips in dataset/sequences/<Gesture name>/ (mp4/avi/mov/mkv). There is no public
labelled dataset for these gestures, so training uses clips you provide and refuses to run (instead of
inventing data) when there are too few. Every clip is split at clip level - windows from one clip never
appear in two splits.

Per frame (resampled to TARGET_FPS so speed does not depend on the video's fps) the model sees 67 numbers:
63 normalised landmarks (wrist-centred, hand-size scaled) + displacement of the wrist from the window start
and its per-step velocity, both in hand-size units. A window is SEQ_LEN consecutive samples.
"""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from src.feature_engineering import normalize_landmarks
from src.preprocessing import VIDEO_EXTS, resize_max_side
from utils import config
from utils.helpers import now_iso, stable_hash

SEQ_LEN = 30
TARGET_FPS = 15
STRIDE = 5
FEATURE_DIM = 67
MIN_PRESENT = 0.8
MAX_GAP = 4
MIN_CLIPS_PER_CLASS = 6
DYNAMIC_MODELS = ["lstm", "cnn1d"]
CACHE_DIR = config.SEQUENCES_DIR / "_cache"
META_FILE = config.MODELS_DIR / "dynamic_metadata.json"
FILES = {"lstm": "lstm_model.keras", "cnn1d": "cnn1d_model.keras"}


class DynamicDataError(RuntimeError):
    pass


@dataclass
class Track:
    t: np.ndarray        # (N,) seconds
    lm: np.ndarray       # (N,63) normalised landmarks, NaN where no hand
    wrist: np.ndarray    # (N,2) wrist pixel position
    size: np.ndarray     # (N,) hand size in pixels


def empty_track() -> Track:
    return Track(np.zeros(0), np.zeros((0, 63), np.float32), np.zeros((0, 2), np.float32), np.zeros(0, np.float32))


class TrackBuilder:
    """Accumulate per-frame detections (best hand) into a Track."""

    def __init__(self):
        self._t, self._lm, self._w, self._s = [], [], [], []

    def add(self, t_s: float, hand) -> None:
        self._t.append(t_s)
        if hand is None:
            self._lm.append(np.full(63, np.nan, np.float32)); self._w.append([np.nan, np.nan]); self._s.append(np.nan)
            return
        n = normalize_landmarks(hand.landmarks_px)
        if n is None:
            return self.add(t_s, None)
        px = hand.landmarks_px
        self._lm.append(n.ravel().astype(np.float32)); self._w.append(px[0, :2].tolist())
        self._s.append(float(np.linalg.norm(px[9, :2] - px[0, :2])))

    def build(self) -> Track:
        if not self._t:
            return empty_track()
        return Track(np.array(self._t), np.vstack(self._lm), np.array(self._w, np.float32), np.array(self._s, np.float32))


def extract_track(video_path: str | Path, detector, max_side: int = 480, step_frames: int = 1,
                  stop=None, progress: Callable[[float], None] | None = None) -> Track:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    tb, i = TrackBuilder(), -1
    try:
        while True:
            if stop is not None and stop.is_set():
                break
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            if i % step_frames:
                continue
            frame, _ = resize_max_side(frame, max_side)
            hands = detector.detect(frame, int(i / fps * 1000))
            tb.add(i / fps, hands[0] if hands else None)
            if progress and total and i % 10 == 0:
                progress(100.0 * i / total)
    finally:
        cap.release()
    return tb.build()


def resample(track: Track, fps: int = TARGET_FPS) -> Track:
    """Nearest-neighbour resample to a uniform grid; grid points far from any sample become NaN."""
    if len(track.t) < 2:
        return track
    grid = np.arange(track.t[0], track.t[-1], 1.0 / fps)
    idx = np.clip(np.searchsorted(track.t, grid), 1, len(track.t) - 1)
    idx = np.where(np.abs(track.t[idx - 1] - grid) <= np.abs(track.t[idx] - grid), idx - 1, idx)
    gap = np.abs(track.t[idx] - grid) > 1.5 / fps
    lm, wr, sz = track.lm[idx].copy(), track.wrist[idx].copy(), track.size[idx].copy()
    lm[gap], wr[gap], sz[gap] = np.nan, np.nan, np.nan
    return Track(grid, lm, wr, sz)


def _fill(a: np.ndarray) -> np.ndarray | None:
    """Linear-interpolate NaN runs of length <= MAX_GAP along axis 0; None if impossible."""
    a = a.copy()
    bad = np.isnan(a).any(axis=tuple(range(1, a.ndim)))
    if bad.mean() > 1 - MIN_PRESENT or bad.all():
        return None
    run = 0
    for b in bad:
        run = run + 1 if b else 0
        if run > MAX_GAP:
            return None
    x = np.arange(len(a))
    flat = a.reshape(len(a), -1)
    for c in range(flat.shape[1]):
        flat[bad, c] = np.interp(x[bad], x[~bad], flat[~bad, c])
    return flat.reshape(a.shape)


def window_features(lm, wrist, size) -> np.ndarray | None:
    lm, wrist, size = _fill(lm), _fill(wrist), _fill(size)
    if lm is None or wrist is None or size is None:
        return None
    s = max(float(np.median(size)), 1e-3)
    disp = (wrist - wrist[0]) / s
    vel = np.vstack([np.zeros((1, 2)), np.diff(wrist, axis=0)]) / s
    return np.hstack([lm, disp, vel]).astype(np.float32)


def make_windows(track: Track, stride: int = STRIDE) -> list[tuple[int, np.ndarray]]:
    out = []
    for s in range(0, len(track.t) - SEQ_LEN + 1, stride):
        sl = slice(s, s + SEQ_LEN)
        f = window_features(track.lm[sl], track.wrist[sl], track.size[sl])
        if f is not None:
            out.append((s, f))
    return out


# ============================================================ training data
def _cached_track(video: Path, cfg: dict, log) -> Track | None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = stable_hash({"f": video.name, "size": video.stat().st_size, "mtime": int(video.stat().st_mtime), **cfg})
    f = CACHE_DIR / f"{video.stem}_{key}.npz"
    if f.exists():
        z = np.load(f)
        return Track(z["t"], z["lm"], z["wrist"], z["size"])
    from src.hand_detection import HandDetector
    with HandDetector(mode="video", max_hands=1) as det:
        tr = resample(extract_track(video, det))
    if len(tr.t) < SEQ_LEN:
        log(f"  skipped {video.name}: shorter than {SEQ_LEN / TARGET_FPS:.1f}s of usable video")
        return None
    np.savez_compressed(f, t=tr.t, lm=tr.lm, wrist=tr.wrist, size=tr.size)
    return tr


def build_sequence_dataset(settings: dict, log) -> dict:
    root = config.SEQUENCES_DIR
    classes = sorted(d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith("_")) if root.exists() else []
    clips = {c: sorted(p for p in (root / c).iterdir() if p.suffix.lower() in VIDEO_EXTS) for c in classes}
    clips = {c: v for c, v in clips.items() if v}
    if len(clips) < 2:
        raise DynamicDataError(
            "No dynamic-gesture clips found. Create one folder per gesture inside dataset/sequences/ "
            f"(e.g. {', '.join(config.DYNAMIC_CLASSES)}) and put at least {MIN_CLIPS_PER_CLASS} short video clips "
            "(2+ seconds, one visible hand, one gesture per clip) in each. Use the Gesture Detection page's "
            "'Add training clip' button or copy the files manually.")
    short = {c: len(v) for c, v in clips.items() if len(v) < MIN_CLIPS_PER_CLASS}
    if short:
        raise DynamicDataError(f"Need at least {MIN_CLIPS_PER_CLASS} clips per gesture; found {short}.")
    rng = random.Random(settings["random_state"])
    cfg = {"fps": TARGET_FPS, "seq": SEQ_LEN, "stride": STRIDE}
    X = {"train": [], "val": [], "test": []}
    y = {"train": [], "val": [], "test": []}
    names = sorted(clips)
    for ci, c in enumerate(names):
        vids = clips[c][:]
        rng.shuffle(vids)
        n_te = max(1, round(.15 * len(vids))); n_va = max(1, round(.15 * len(vids)))
        split_of = {v: ("test" if i < n_te else "val" if i < n_te + n_va else "train") for i, v in enumerate(vids)}
        for v in vids:
            tr = _cached_track(v, cfg, log)
            if tr is None:
                continue
            for _, f in make_windows(tr):
                X[split_of[v]].append(f); y[split_of[v]].append(ci)
        log(f"  {c}: {len(vids)} clips")
    for s in X:
        if not X[s] or len(set(y[s])) < len(names):
            raise DynamicDataError(f"The '{s}' split lacks windows for some gesture. Add more/longer clips "
                                   "with a clearly visible hand.")
    return {"classes": names, **{f"X_{s}": np.stack(X[s]) for s in X}, **{f"y_{s}": np.array(y[s]) for s in y}}


# ================================================================ models
def _build_model(name: str, n_classes: int):
    from tensorflow import keras
    L = keras.layers
    inp = keras.Input((SEQ_LEN, FEATURE_DIM))
    x = L.GaussianNoise(0.05)(inp)
    if name == "lstm":
        x = L.LSTM(64, return_sequences=True)(x); x = L.Dropout(0.3)(x)
        x = L.LSTM(32)(x); x = L.Dense(32, activation="relu")(x)
    else:
        x = L.Conv1D(64, 5, padding="same", activation="relu")(x); x = L.BatchNormalization()(x)
        x = L.Conv1D(64, 5, padding="same", activation="relu")(x); x = L.MaxPooling1D(2)(x)
        x = L.Conv1D(128, 3, padding="same", activation="relu")(x); x = L.GlobalMaxPooling1D()(x)
    x = L.Dropout(0.3)(x)
    m = keras.Model(inp, L.Dense(n_classes, activation="softmax")(x))
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def train_dynamic_models(names: list[str], settings: dict, log, progress=lambda p, m: None) -> dict:
    try:
        from tensorflow import keras
    except ImportError as e:
        raise DynamicDataError("TensorFlow is required for LSTM / 1D-CNN (pip install tensorflow).") from e
    from sklearn.metrics import confusion_matrix
    from src.model_evaluation import compute_metrics, plot_confusion_matrix
    import matplotlib.pyplot as plt

    log("Dynamic gestures: building sequence dataset from dataset/sequences/ ...")
    d = build_sequence_dataset(settings, log)
    classes = d["classes"]
    log(f"  windows train/val/test: {len(d['y_train'])}/{len(d['y_val'])}/{len(d['y_test'])} | classes: {classes}")
    mean = d["X_train"].mean(axis=(0, 1)); std = d["X_train"].std(axis=(0, 1)) + 1e-6
    norm = lambda a: ((a - mean) / std).astype(np.float32)                                  # noqa: E731
    Xtr, Xva, Xte = norm(d["X_train"]), norm(d["X_val"]), norm(d["X_test"])
    counts = np.bincount(d["y_train"], minlength=len(classes))
    cw = {i: float(len(d["y_train"]) / (len(classes) * max(c, 1))) for i, c in enumerate(counts)}
    results = {}
    keras.utils.set_random_seed(settings["random_state"])
    for k, name in enumerate(names):
        progress(10 + 80 * k / len(names), f"Training {name}")
        model = _build_model(name, len(classes))
        t0 = time.perf_counter()
        model.fit(Xtr, d["y_train"], validation_data=(Xva, d["y_val"]), epochs=60, batch_size=32, class_weight=cw,
                  verbose=0, callbacks=[keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
                                        keras.callbacks.ReduceLROnPlateau(patience=4, factor=.5)])
        tt = time.perf_counter() - t0
        pv, pt = model.predict(Xva, verbose=0), model.predict(Xte, verbose=0)
        mv = compute_metrics(d["y_val"], pv.argmax(1), pv, len(classes))
        mt = compute_metrics(d["y_test"], pt.argmax(1), pt, len(classes))
        path = config.MODELS_DIR / FILES[name]
        tmp = path.with_name(path.stem + ".tmp.keras")
        model.save(tmp)
        re = keras.models.load_model(tmp, compile=False)
        if not np.allclose(re.predict(Xva[:8], verbose=0), pv[:8], atol=1e-4):
            tmp.unlink(missing_ok=True)
            log(f"[{name}] saved model failed the reload check - NOT saved"); continue
        os.replace(tmp, path)
        log(f"[{name}] val acc={mv['accuracy']:.3f} f1={mv['f1_macro']:.3f} | test acc={mt['accuracy']:.3f} | {tt:.0f}s")
        fig = plot_confusion_matrix(confusion_matrix(d["y_test"], pt.argmax(1), labels=range(len(classes))), classes,
                                    f"{name} - dynamic gestures (test windows)")
        fig.savefig(config.TRAINING_REPORT_DIR / f"dynamic_confusion_{name}.png", dpi=130); plt.close(fig)
        results[name] = {"file": path.name, "train_time_s": tt, "validation": mv, "test": mt}
    if not results:
        raise DynamicDataError("No dynamic model trained successfully.")
    best = max(results, key=lambda n: (results[n]["validation"]["accuracy"], results[n]["validation"]["f1_macro"]))
    META_FILE.write_text(json.dumps({
        "created": now_iso(), "classes": classes, "seq_len": SEQ_LEN, "target_fps": TARGET_FPS,
        "stride": STRIDE, "feature_dim": FEATURE_DIM, "mean": mean.tolist(), "std": std.tolist(),
        "best_model": best, "selected_by": "validation accuracy", "models": results,
        "windows": {"train": int(len(d["y_train"])), "val": int(len(d["y_val"])), "test": int(len(d["y_test"]))}},
        indent=2), encoding="utf-8")
    pd.DataFrame([{"model": n, **{f"val_{k}": v for k, v in r["validation"].items()},
                   **{f"test_{k}": v for k, v in r["test"].items()}, "train_time_s": r["train_time_s"]}
                  for n, r in results.items()]).to_csv(config.TRAINING_REPORT_DIR / "dynamic_results.csv", index=False)
    log(f"Dynamic gestures: best model = {best}")
    return results


# ============================================================ inference
def smooth_probabilities(P: np.ndarray, k: int = 3) -> np.ndarray:
    if len(P) == 0 or k <= 1:
        return P
    out = np.empty_like(P)
    for i in range(len(P)):
        out[i] = P[max(0, i - k + 1):i + 1].mean(axis=0)
    return out


class DynamicRecognizer:
    def __init__(self, settings: dict | None = None):
        self.settings = settings or config.load_settings()
        self.meta = None
        self.error: str | None = None
        self._models: dict = {}
        if not META_FILE.exists():
            self.error = ("No trained dynamic-gesture models. Add clips to dataset/sequences/<gesture>/ and run "
                          "python training_model.py --models lstm cnn1d")
            return
        try:
            self.meta = json.loads(META_FILE.read_text(encoding="utf-8"))
            self.mean = np.array(self.meta["mean"], np.float32); self.std = np.array(self.meta["std"], np.float32)
            if self.meta["feature_dim"] != FEATURE_DIM or self.meta["seq_len"] != SEQ_LEN:
                self.error = "Dynamic models were trained with a different window/feature layout. Retrain."
        except Exception as e:                                               # noqa: BLE001
            self.error = f"Dynamic metadata unreadable: {e}"

    @property
    def ready(self) -> bool:
        return self.error is None

    def available(self) -> list[str]:
        return [n for n, m in (self.meta or {}).get("models", {}).items() if (config.MODELS_DIR / m["file"]).exists()]

    def _model(self, name: str):
        if name not in self._models:
            try:
                from tensorflow import keras
            except ImportError as e:
                raise RuntimeError("TensorFlow is required for dynamic gesture recognition.") from e
            self._models[name] = keras.models.load_model(config.MODELS_DIR / self.meta["models"][name]["file"], compile=False)
        return self._models[name]

    def predict_track(self, track: Track, model_name: str | None = None, min_conf: float | None = None,
                      smoothing: int = 3, stride: int = 3) -> list[dict]:
        """Slide a window over a track. Returns one dict per window; label is 'Unknown' when the window is
        incomplete (hand missing), or the smoothed confidence is below the threshold."""
        if not self.ready:
            raise RuntimeError(self.error)
        name = model_name or self.meta["best_model"]
        thr = float(min_conf if min_conf is not None else self.settings.get("min_prediction_confidence", 0.5))
        tr = resample(track)
        classes = self.meta["classes"]
        if len(tr.t) < SEQ_LEN:
            return []
        wins = []
        for s in range(0, len(tr.t) - SEQ_LEN + 1, stride):
            sl = slice(s, s + SEQ_LEN)
            wins.append((s, window_features(tr.lm[sl], tr.wrist[sl], tr.size[sl])))
        ok = [(s, f) for s, f in wins if f is not None]
        P = np.zeros((len(wins), len(classes)), np.float32)
        if ok:
            pr = self._model(name).predict(((np.stack([f for _, f in ok]) - self.mean) / self.std).astype(np.float32), verbose=0)
            it = iter(pr)
            for i, (_, f) in enumerate(wins):
                if f is not None:
                    P[i] = next(it)
        valid = np.array([f is not None for _, f in wins])
        Ps = smooth_probabilities(P, smoothing)
        out = []
        for i, (s, _) in enumerate(wins):
            c = int(Ps[i].argmax()); conf = float(Ps[i][c])
            known = valid[i] and conf >= thr
            out.append({"start_s": float(tr.t[s]), "end_s": float(tr.t[s + SEQ_LEN - 1]),
                        "label": classes[c] if known else "Unknown", "confidence": conf if valid[i] else 0.0,
                        "top": classes[c] if valid[i] else "-"})
        return out


def segments(preds: list[dict]) -> list[dict]:
    """Merge consecutive windows with the same label into time segments."""
    segs: list[dict] = []
    for p in preds:
        if segs and segs[-1]["label"] == p["label"]:
            segs[-1]["end_s"] = p["end_s"]; segs[-1]["_c"].append(p["confidence"])
        else:
            segs.append({"label": p["label"], "start_s": p["start_s"], "end_s": p["end_s"], "_c": [p["confidence"]]})
    for s in segs:
        s["confidence"] = float(np.mean(s.pop("_c")))
    return segs
