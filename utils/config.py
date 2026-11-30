"""Central configuration: paths, gesture classes, dataset sources, user settings.

All paths are relative to the project root so the folder can be moved freely.
User-editable options live in ``settings.json`` (created on first save); any
key missing from it falls back to ``DEFAULT_SETTINGS``.
"""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = ROOT / "dataset"
RAW_DIR = DATASET_DIR / "raw"
EXTRACTED_DIR = DATASET_DIR / "extracted"
PROCESSED_DIR = DATASET_DIR / "processed"
LANDMARKS_DIR = DATASET_DIR / "landmarks"
SEQUENCES_DIR = DATASET_DIR / "sequences"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
TRAINING_REPORT_DIR = REPORTS_DIR / "training"
LOGS_DIR = ROOT / "logs"
ASSETS_DIR = ROOT / "assets"
DB_PATH = ROOT / "database" / "gesture_system.db"
SETTINGS_FILE = ROOT / "settings.json"

HAND_LANDMARKER_PATH = ASSETS_DIR / "hand_landmarker.task"
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# --------------------------------------------------------------------------
# Gesture classes
# --------------------------------------------------------------------------
STATIC_CLASSES = [
    "Open Palm", "Closed Fist", "Thumbs Up", "Thumbs Down", "Peace Sign",
    "OK Sign", "Pointing", "Rock Sign", "Three Fingers", "Call Me",
]
DYNAMIC_CLASSES = ["Waving", "Swipe Left", "Swipe Right", "Swipe Up", "Swipe Down"]

# HaGRID folder name -> our class name. Add rows here to support more classes.
HAGRID_TO_GESTURE = {
    "palm": "Open Palm", "fist": "Closed Fist", "like": "Thumbs Up",
    "dislike": "Thumbs Down", "peace": "Peace Sign", "ok": "OK Sign",
    "one": "Pointing", "rock": "Rock Sign", "three": "Three Fingers",
    "call": "Call Me",
}
# Leap Motion folder name -> our class name (only shapes that match a class).
LEAP_TO_GESTURE = {
    "01_palm": "Open Palm", "03_fist": "Closed Fist",
    "06_index": "Pointing", "07_ok": "OK Sign",
}

# --------------------------------------------------------------------------
# Dataset sources (official links)
# --------------------------------------------------------------------------
HAGRID_REPO = "https://github.com/hukenovs/hagrid"
HAGRID_BASE = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets"
HAGRID_ANNOTATIONS_URL = f"{HAGRID_BASE}/hagrid_v2/annotations_with_landmarks/annotations.zip"
HAGRID_512_URL = f"{HAGRID_BASE}/hagrid_v2/hagridv2_512.zip"   # all classes, min side 512 px (119 GB)
# Classes that live in the "v2" per-class folder; every other class is in the
# "new_554800" folder (see the HaGRID README download table).
HAGRID_V2_CLASSES = {
    "one", "rock", "three3", "grabbing", "grip", "hand_heart", "hand_heart2",
    "holy", "little_finger", "middle_finger", "point", "take_picture",
    "thumb_index", "thumb_index2", "timeout", "xsign", "three_gun", "no_gesture",
}


def hagrid_class_zip_url(cls: str) -> str:
    if cls in HAGRID_V2_CLASSES:
        return f"{HAGRID_BASE}/hagrid_v2/hagrid_v2_zip/{cls}.zip"
    return f"{HAGRID_BASE}/hagrid/hagrid_dataset_new_554800/hagrid_dataset/{cls}.zip"


KAGGLE_LEAP_SLUG = "gti-upm/leapgestrecog"
KAGGLE_LEAP_URL = "https://www.kaggle.com/datasets/gti-upm/leapgestrecog"

# --------------------------------------------------------------------------
# User settings
# --------------------------------------------------------------------------
DEFAULT_SETTINGS = {
    "datasets": ["hagrid"],                    # "hagrid", "leap"
    "hagrid_source": "per_class",              # "per_class" (40 GB zips, read remotely) or "hagrid_512"
    "gesture_classes": list(STATIC_CLASSES),
    "samples_per_class": {"train": 300, "val": 60, "test": 90},
    "max_images_per_user_per_class": 3,
    "min_samples_per_class": 30,
    "models": ["random_forest", "svm", "knn", "decision_tree", "mlp"],
    "random_state": 42,
    "mirror_augmentation": True,               # add mirrored copies of TRAIN samples only
    "landmark_extraction": {
        "max_image_side": 960,
        "min_detection_confidence": 0.5,
        "min_hand_presence_confidence": 0.5,
        "min_hand_score": 0.6,
    },
    "download_workers": 8,
    "mirrored_input": False,                   # True only for selfie-mirrored images
    "min_prediction_confidence": 0.5,
    "video_frame_skip": 2,
    "video_max_side": 640,
}


def load_settings() -> dict:
    s = deepcopy(DEFAULT_SETTINGS)
    if SETTINGS_FILE.exists():
        try:
            user = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            _deep_update(s, user)
        except (OSError, json.JSONDecodeError):
            pass
    return s


def save_settings(settings: dict) -> None:
    SETTINGS_FILE.write_text(json.dumps(settings, indent=2), encoding="utf-8")


def _deep_update(base: dict, new: dict) -> None:
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v


def ensure_dirs() -> None:
    for d in (RAW_DIR, EXTRACTED_DIR, PROCESSED_DIR, LANDMARKS_DIR, SEQUENCES_DIR,
              MODELS_DIR, REPORTS_DIR, TRAINING_REPORT_DIR, LOGS_DIR, ASSETS_DIR,
              ASSETS_DIR / "icons", ASSETS_DIR / "images", DB_PATH.parent):
        d.mkdir(parents=True, exist_ok=True)
