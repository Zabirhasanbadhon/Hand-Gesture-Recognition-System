"""MediaPipe Hand Landmarker wrapper + drawing helpers."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.dataset_downloader import ensure_hand_landmarker_model
from utils import config

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
    (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
    (18, 19), (19, 20), (0, 17),
]


@dataclass
class HandResult:
    landmarks_norm: np.ndarray      # (21, 3) x,y in [0,1] image fractions, z relative to wrist
    landmarks_px: np.ndarray        # (21, 3) x*w, y*h, z*w  -> aspect-correct, used for features
    handedness: str                 # "Left" / "Right" (physical hand, see mirrored_input)
    score: float                    # handedness / detection score
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels


class HandDetector:
    """21-landmark hand detector.

    mode="image" for independent images, mode="video" for frame sequences (enables
    MediaPipe's tracking; timestamps must increase). ``mirrored_input`` says whether
    the image is a selfie-style mirrored frame. MediaPipe assumes mirrored input when
    labelling hands, so for normal (non-mirrored) uploads the label is swapped.
    """

    def __init__(self, mode: str = "image", max_hands: int = 2, min_detection: float = 0.5,
                 min_presence: float = 0.5, min_tracking: float = 0.5, mirrored_input: bool = False):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self.mode = mode
        self.mirrored_input = mirrored_input
        model_path = ensure_hand_landmarker_model()
        base = BaseOptions(model_asset_buffer=model_path.read_bytes())   # buffer: safe for non-ASCII paths
        running = vision.RunningMode.VIDEO if mode == "video" else vision.RunningMode.IMAGE
        opts = vision.HandLandmarkerOptions(
            base_options=base, running_mode=running, num_hands=max_hands,
            min_hand_detection_confidence=min_detection,
            min_hand_presence_confidence=min_presence,
            min_tracking_confidence=min_tracking)
        self._lm = vision.HandLandmarker.create_from_options(opts)
        self._last_ts = -1

    def detect(self, img_bgr: np.ndarray, timestamp_ms: int | None = None) -> list[HandResult]:
        h, w = img_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        if self.mode == "video":
            ts = int(timestamp_ms if timestamp_ms is not None else self._last_ts + 33)
            ts = max(ts, self._last_ts + 1)            # MediaPipe requires strictly increasing timestamps
            self._last_ts = ts
            res = self._lm.detect_for_video(mp_img, ts)
        else:
            res = self._lm.detect(mp_img)

        hands: list[HandResult] = []
        for pts, handed in zip(res.hand_landmarks, res.handedness):
            norm = np.array([[p.x, p.y, p.z] for p in pts], dtype=np.float32)
            px = norm * np.array([w, h, w], dtype=np.float32)
            label = handed[0].category_name
            if not self.mirrored_input:
                label = "Left" if label == "Right" else "Right"
            x1, y1 = np.clip(px[:, 0].min(), 0, w - 1), np.clip(px[:, 1].min(), 0, h - 1)
            x2, y2 = np.clip(px[:, 0].max(), 0, w - 1), np.clip(px[:, 1].max(), 0, h - 1)
            hands.append(HandResult(norm, px, label, float(handed[0].score),
                                    (int(x1), int(y1), int(x2), int(y2))))
        hands.sort(key=lambda r: -r.score)
        return hands

    def close(self) -> None:
        self._lm.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def draw_hands(img_bgr: np.ndarray, hands: list[HandResult], labels: list[str] | None = None,
               color=(80, 200, 120)) -> np.ndarray:
    """Return a copy of the image with landmarks, connections, bbox and handedness drawn."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    thick = max(1, int(round(min(h, w) / 400)))
    for i, hand in enumerate(hands):
        pts = [(int(x), int(y)) for x, y, _ in hand.landmarks_px]
        for a, b in HAND_CONNECTIONS:
            cv2.line(out, pts[a], pts[b], (230, 230, 230), thick, cv2.LINE_AA)
        for p in pts:
            cv2.circle(out, p, thick + 2, color, -1, cv2.LINE_AA)
        x1, y1, x2, y2 = hand.bbox
        cv2.rectangle(out, (x1 - 8, y1 - 8), (x2 + 8, y2 + 8), color, thick)
        text = f"{hand.handedness} {hand.score:.2f}"
        if labels and i < len(labels) and labels[i]:
            text = f"{labels[i]} | {text}"
        scale = max(0.5, min(h, w) / 900)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        ty = max(th + 6, y1 - 12)
        cv2.rectangle(out, (x1 - 8, ty - th - 6), (x1 - 8 + tw + 8, ty + 4), (40, 40, 40), -1)
        cv2.putText(out, text, (x1 - 4, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return out
