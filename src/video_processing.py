"""Frame-by-frame video recognition with tracking, smoothing, transitions and annotated export."""
from __future__ import annotations

import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import pandas as pd

from src.gesture_prediction import GesturePredictor
from src.hand_detection import HandDetector, draw_hands
from src.preprocessing import resize_max_side, validate_video_file


@dataclass
class VideoResult:
    timeline: pd.DataFrame                 # one row per detected hand per processed frame
    transitions: list[dict]                # {start_s, end_s, gesture}
    frequency: pd.DataFrame                # gesture, frames, percent, segments
    duration_s: float
    fps: float
    frames_processed: int
    frames_total: int
    processing_s: float
    output_path: Path | None
    dominant: str
    mean_confidence: float
    cancelled: bool = False
    model_name: str = ""


def fmt_time(seconds: float) -> str:
    m, s = divmod(float(seconds), 60)
    return f"{int(m):02d}:{s:05.2f}"


def compute_transitions(primary: list[tuple[float, str | None]], min_len: int = 2) -> list[dict]:
    """Collapse per-frame (time, gesture|None) into stable segments, dropping runs shorter than min_len."""
    runs, cur = [], None
    for t, g in primary:
        if cur and cur["gesture"] == g:
            cur["end_s"], cur["n"] = t, cur["n"] + 1
        else:
            cur = {"gesture": g, "start_s": t, "end_s": t, "n": 1}
            runs.append(cur)
    runs = [r for r in runs if r["gesture"] is None or r["n"] >= min_len]      # drop 1-frame blips
    merged: list[dict] = []
    for r in runs:                      # neighbours that became equal merge; "no hand" gaps keep segments apart
        if merged and merged[-1]["gesture"] == r["gesture"]:
            merged[-1]["end_s"] = r["end_s"]
        else:
            merged.append({"gesture": r["gesture"], "start_s": r["start_s"], "end_s": r["end_s"]})
    merged = [m for m in merged if m["gesture"] is not None]
    return merged


def process_video(path: str | Path, predictor: GesturePredictor, model_name: str | None, settings: dict,
                  frame_cb: Callable | None = None, progress_cb: Callable[[float], None] | None = None,
                  stop_event: threading.Event | None = None, pause_event: threading.Event | None = None,
                  export_path: str | Path | None = None) -> VideoResult:
    ok, why = validate_video_file(path)
    if not ok:
        raise ValueError(f"Invalid video: {why}")
    model_name = predictor.resolve(model_name)
    skip = max(1, int(settings.get("video_frame_skip", 2)))
    max_side = int(settings.get("video_max_side", 640))
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    detector = HandDetector(mode="video", max_hands=2, mirrored_input=bool(settings.get("mirrored_input", False)))
    writer, rows, primary = None, [], []
    recent: deque = deque(maxlen=5)
    t0, idx, processed, cancelled = time.perf_counter(), -1, 0, False
    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                cancelled = True
                break
            while pause_event is not None and pause_event.is_set() and not (stop_event and stop_event.is_set()):
                time.sleep(0.05)
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if idx % skip:
                continue
            frame, _ = resize_max_side(frame, max_side)
            t_s = idx / fps
            hands = detector.detect(frame, int(t_s * 1000))
            preds = predictor.classify_hands(frame, hands, model_name)
            for p in preds:
                wx, wy = float(p.hand.landmarks_norm[0, 0]), float(p.hand.landmarks_norm[0, 1])
                rows.append({"frame": idx, "time_s": round(t_s, 3), "time": fmt_time(t_s), "hand": p.hand.handedness,
                             "gesture": p.label, "confidence": round(p.confidence, 4),
                             "wrist_x": round(wx, 4), "wrist_y": round(wy, 4)})
            if preds:
                recent.append(preds[0].label)                       # highest-scoring hand drives smoothing
                smooth = Counter(recent).most_common(1)[0][0]
            else:
                recent.clear()
                smooth = None
            primary.append((t_s, smooth))
            ann = draw_hands(frame, [p.hand for p in preds], [f"{p.label} {p.confidence:.0%}" for p in preds])
            cv2.putText(ann, f"{fmt_time(t_s)}  {smooth or 'no hand'}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (255, 255, 255), 2, cv2.LINE_AA)
            if export_path is not None:
                if writer is None:
                    h, w = ann.shape[:2]
                    writer = cv2.VideoWriter(str(export_path), cv2.VideoWriter_fourcc(*"mp4v"), fps / skip, (w, h))
                    if not writer.isOpened():
                        raise RuntimeError("Could not create the output video file.")
                writer.write(ann)
            processed += 1
            if frame_cb:
                frame_cb(ann, {"time_s": t_s, "gesture": smooth, "preds": preds})
            if progress_cb and total:
                progress_cb(min(100.0, 100.0 * idx / total))
    finally:
        cap.release()
        detector.close()
        if writer is not None:
            writer.release()

    tl = pd.DataFrame(rows, columns=["frame", "time_s", "time", "hand", "gesture", "confidence", "wrist_x", "wrist_y"])
    trans = compute_transitions(primary)
    seg_count = Counter(t["gesture"] for t in trans)
    counted = [g for _, g in primary if g is not None]
    freq = pd.DataFrame([{"gesture": g, "frames": n, "percent": round(100 * n / len(counted), 1),
                          "segments": seg_count.get(g, 0)} for g, n in Counter(counted).most_common()],
                        columns=["gesture", "frames", "percent", "segments"])
    known = tl[tl["gesture"] != "Unknown"]
    dominant = freq.iloc[0]["gesture"] if len(freq) else "No hand detected"
    return VideoResult(tl, trans, freq, (idx + 1) / fps, fps, processed, total, time.perf_counter() - t0,
                       Path(export_path) if export_path and writer is not None else None, dominant,
                       float(known["confidence"].mean()) if len(known) else 0.0, cancelled, model_name)
