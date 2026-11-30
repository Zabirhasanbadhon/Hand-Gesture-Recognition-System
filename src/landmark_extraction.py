"""Run MediaPipe on every manifest image and store raw landmarks (resumable).

Stored in dataset/landmarks/raw_landmarks.csv: one row per image with the best hand's
63 landmark values (x*w, y*h, z*w pixel space). Images with no hand / unreadable
images are listed in failed_images.csv and are never used for training.
Extraction is skipped for images already processed with an identical configuration.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Callable

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.dataset_downloader import ensure_hand_landmarker_model
from src.preprocessing import read_image_bgr, resize_max_side
from utils import config
from utils.helpers import atomic_write_text, stable_hash

RAW_CSV = config.LANDMARKS_DIR / "raw_landmarks.csv"
FAILED_CSV = config.LANDMARKS_DIR / "failed_images.csv"
CFG_JSON = config.LANDMARKS_DIR / "extraction_config.json"
LM_COLS = [f"{a}{i}" for i in range(21) for a in "xyz"]

_DET = None
_CFG: dict = {}


def extraction_config(settings: dict) -> dict:
    c = dict(settings["landmark_extraction"])
    c["model"] = "hand_landmarker.task/float16/1"
    c["num_hands"] = 1
    return c


def best_hand(detector, img_bgr: np.ndarray, max_side: int):
    """Detect on a (possibly downscaled) image; returns a HandResult in ORIGINAL pixel units or None."""
    h0, w0 = img_bgr.shape[:2]
    small, scale = resize_max_side(img_bgr, max_side)
    hands = detector.detect(small)
    if not hands:
        return None
    hand = hands[0]
    hand.landmarks_px = hand.landmarks_norm * np.array([w0, h0, w0], dtype=np.float32)
    return hand


def _init_worker(cfg: dict) -> None:
    global _DET, _CFG
    from src.hand_detection import HandDetector
    _CFG = cfg
    _DET = HandDetector(mode="image", max_hands=1, min_detection=cfg["min_detection_confidence"],
                        min_presence=cfg["min_hand_presence_confidence"], mirrored_input=False)


def _process(rel_path: str):
    img = read_image_bgr(config.ROOT / rel_path)
    if img is None:
        return rel_path, "unreadable", None, 0.0, None
    hand = best_hand(_DET, img, _CFG["max_image_side"])
    if hand is None:
        return rel_path, "no_hand", None, 0.0, None
    if hand.score < _CFG["min_hand_score"]:
        return rel_path, "low_score", None, hand.score, None
    return rel_path, "ok", hand.handedness, hand.score, hand.landmarks_px.ravel()


def extract_landmarks(manifest: pd.DataFrame, settings: dict, workers: int | None = None,
                      force: bool = False, log: Callable[[str], None] = print,
                      progress: Callable[[float, str], None] = lambda p, m: None) -> pd.DataFrame:
    """Return manifest rows joined with landmark columns (only successfully extracted images)."""
    cfg = extraction_config(settings)
    sig = stable_hash(cfg)
    config.LANDMARKS_DIR.mkdir(parents=True, exist_ok=True)
    if force or not CFG_JSON.exists() or json.loads(CFG_JSON.read_text()).get("signature") != sig:
        for f in (RAW_CSV, FAILED_CSV):
            f.unlink(missing_ok=True)
        atomic_write_text(CFG_JSON, json.dumps({"signature": sig, "config": cfg}))

    done = pd.read_csv(RAW_CSV) if RAW_CSV.exists() else pd.DataFrame(columns=["path", "hand", "score"] + LM_COLS)
    failed = pd.read_csv(FAILED_CSV) if FAILED_CSV.exists() else pd.DataFrame(columns=["path", "reason"])
    seen = set(done["path"]) | set(failed["path"])
    todo = [p for p in manifest["path"] if p not in seen]
    log(f"Landmarks: {len(done)} cached, {len(failed)} cached failures, {len(todo)} to extract")

    if todo:
        ensure_hand_landmarker_model()      # once, in the main process
        workers = workers or max(1, min((os.cpu_count() or 2) - 1, 8))
        ok_rows, bad_rows, flushed = [], [], 0
        handled: set[str] = set()

        def flush():
            nonlocal ok_rows, bad_rows
            if ok_rows:
                pd.DataFrame(ok_rows).to_csv(RAW_CSV, mode="a", header=not RAW_CSV.exists(), index=False)
            if bad_rows:
                pd.DataFrame(bad_rows).to_csv(FAILED_CSV, mode="a", header=not FAILED_CSV.exists(), index=False)
            ok_rows, bad_rows = [], []

        def handle(res):
            nonlocal flushed
            path, status, hand, score, vec = res
            handled.add(path)
            if status == "ok":
                row = {"path": path, "hand": hand, "score": round(float(score), 4)}
                row.update(dict(zip(LM_COLS, vec.astype(np.float32).tolist())))
                ok_rows.append(row)
            else:
                bad_rows.append({"path": path, "reason": status})
            flushed += 1
            if flushed % 200 == 0:
                flush()
            if flushed % 20 == 0:
                progress(35 + 20 * flushed / len(todo), f"Extracting landmarks {flushed}/{len(todo)}")

        def run_inline(paths):
            _init_worker(cfg)
            for p in tqdm(paths, desc="MediaPipe landmarks (1 process)", unit="img"):
                handle(_process(p))

        if workers == 1:
            run_inline(todo)
        else:
            try:
                with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(cfg,)) as ex:
                    for res in tqdm(ex.map(_process, todo, chunksize=8), total=len(todo),
                                    desc=f"MediaPipe landmarks ({workers} workers)", unit="img"):
                        handle(res)
            except BrokenProcessPool:
                flush()
                rest = [p for p in todo if p not in handled]
                log(f"WARNING: a worker process crashed; continuing the remaining {len(rest)} images in a "
                    "single process (slower). If this crashes too, the traceback below shows the real cause.")
                run_inline(rest)
        flush()
        done = pd.read_csv(RAW_CSV)
        failed = pd.read_csv(FAILED_CSV) if FAILED_CSV.exists() else failed

    merged = manifest.merge(done, on="path", how="inner")
    n_fail = len(manifest) - len(merged)
    if n_fail:
        reasons = failed[failed["path"].isin(manifest["path"])]["reason"].value_counts().to_dict()
        log(f"Landmarks: {n_fail} of {len(manifest)} images produced no usable hand and were dropped {reasons}")
    return merged.reset_index(drop=True)
