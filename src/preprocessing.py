"""Image / video validation and preprocessing shared by training and prediction."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def read_image_bgr(path: str | Path) -> np.ndarray | None:
    """cv2.imread replacement that also works with non-ASCII Windows paths."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        return None


def decode_image_bytes(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size else None


def validate_image_file(path: str | Path) -> tuple[bool, str]:
    p = Path(path)
    if not p.exists():
        return False, "file does not exist"
    if p.suffix.lower() not in IMAGE_EXTS:
        return False, f"unsupported image type '{p.suffix}' (use JPG, JPEG, PNG or BMP)"
    img = read_image_bgr(p)
    if img is None:
        return False, "file is corrupted or not a readable image"
    if img.shape[0] < 32 or img.shape[1] < 32:
        return False, "image is too small (minimum 32x32 pixels)"
    return True, "ok"


def validate_video_file(path: str | Path) -> tuple[bool, str]:
    p = Path(path)
    if not p.exists():
        return False, "file does not exist"
    if p.suffix.lower() not in VIDEO_EXTS:
        return False, f"unsupported video type '{p.suffix}' (use MP4, AVI, MOV or MKV)"
    cap = cv2.VideoCapture(str(p))
    try:
        if not cap.isOpened():
            return False, "video could not be opened (corrupted or unsupported codec)"
        ok, frame = cap.read()
        if not ok or frame is None:
            return False, "video contains no readable frames"
    finally:
        cap.release()
    return True, "ok"


def resize_max_side(img: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Downscale so the longest side is <= max_side. Returns (image, scale)."""
    h, w = img.shape[:2]
    m = max(h, w)
    if max_side and m > max_side:
        s = max_side / m
        return cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA), s
    return img, 1.0


def crop_with_padding(img: np.ndarray, bbox: tuple[int, int, int, int], pad: float = 0.25) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    h, w = img.shape[:2]
    pw, ph = int((x2 - x1) * pad), int((y2 - y1) * pad)
    x1, y1, x2, y2 = max(0, x1 - pw), max(0, y1 - ph), min(w, x2 + pw), min(h, y2 + ph)
    return img[y1:y2, x1:x2]


def preprocess_for_cnn(img_bgr: np.ndarray, size: int = 128) -> np.ndarray:
    """Square resize + RGB, float32 in 0..255. The Keras image models contain their own Rescaling layer."""
    rgb = cv2.cvtColor(cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32)
