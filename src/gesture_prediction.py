"""Load trained static-gesture models and classify hands (images, video frames).

The prediction path uses exactly the training feature code (feature_engineering) and the scaler
saved by training. Models are verified for compatibility before use; problems are reported in
``predictor.error`` / ``predictor.warnings`` instead of raising, so the GUI can show them.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field

import joblib
import numpy as np

from src.feature_engineering import FEATURE_VERSION, N_FEATURES, landmarks_to_features
from src.hand_detection import HandDetector, HandResult, draw_hands
from src.preprocessing import crop_with_padding, preprocess_for_cnn
from utils import config

NO_MODELS_MSG = ("No trained models were found. Training must be completed before prediction: "
                 "run  python training_model.py  (or use the Model Training page).")


@dataclass
class HandPrediction:
    hand: HandResult
    label: str                       # "Unknown" when confidence < threshold
    confidence: float
    raw_label: str                   # top class regardless of threshold
    probabilities: dict[str, float] = field(default_factory=dict)


@dataclass
class ImagePrediction:
    predictions: list[HandPrediction]
    annotated: np.ndarray
    duration_s: float
    model_name: str


class GesturePredictor:
    def __init__(self, settings: dict | None = None):
        self.settings = settings or config.load_settings()
        self.meta: dict | None = None
        self.scaler = self.label_encoder = None
        self.classes: list[str] = []
        self.error: str | None = None
        self.warnings: list[str] = []
        self._registry: dict[str, dict] = {}
        self._loaded: dict[str, object] = {}
        self._detector: HandDetector | None = None
        self._lock = threading.Lock()
        self._load_metadata()

    # ------------------------------------------------------------------ loading
    def _load_metadata(self) -> None:
        mf = config.MODELS_DIR / "model_metadata.json"
        if not mf.exists():
            self.error = NO_MODELS_MSG
            return
        try:
            self.meta = json.loads(mf.read_text(encoding="utf-8"))
            self.scaler = joblib.load(config.MODELS_DIR / "scaler.pkl")
            self.label_encoder = joblib.load(config.MODELS_DIR / "label_encoder.pkl")
        except Exception as e:                                              # noqa: BLE001
            self.error = f"Model files are unreadable ({type(e).__name__}: {e}). Re-run training."
            return
        self.classes = [str(c) for c in self.label_encoder.classes_]
        if self.meta.get("feature_version") != FEATURE_VERSION or self.meta.get("n_features") != N_FEATURES:
            self.error = ("Models were trained with a different feature version than this code "
                          f"({self.meta.get('feature_version')} vs {FEATURE_VERSION}). Re-run training.")
            return
        if getattr(self.scaler, "n_features_in_", N_FEATURES) != N_FEATURES:
            self.error = "Saved scaler does not match the feature size. Re-run training."
            return
        if list(self.meta.get("classes", [])) != self.classes:
            self.error = "Class list in metadata and label encoder disagree. Re-run training."
            return
        try:
            import sklearn
            if sklearn.__version__.split(".")[:2] != str(self.meta.get("sklearn_version", "")).split(".")[:2]:
                self.warnings.append(f"Models trained with scikit-learn {self.meta.get('sklearn_version')}, "
                                     f"installed {sklearn.__version__}. Retrain if loading fails.")
        except ImportError:
            pass
        for name, info in self.meta.get("models", {}).items():
            path = config.MODELS_DIR / info["file"]
            if path.exists():
                self._registry[name] = {"path": path, "kind": info.get("kind", "sklearn"),
                                        "size": int(info.get("image_size") or 128)}
        if not self._registry:
            self.error = "Metadata exists but no model files were found in models/. Re-run training."

    @property
    def ready(self) -> bool:
        return self.error is None

    @property
    def best_name(self) -> str | None:
        return self.meta["best_model"]["name"] if self.meta else None

    def available(self) -> list[str]:
        return sorted(self._registry)

    def resolve(self, name: str | None) -> str:
        if not self.ready:
            raise RuntimeError(self.error)
        if not name or name.lower().startswith("best"):
            name = self.best_name
        if name not in self._registry:
            raise KeyError(f"Model '{name}' is not available. Available: {', '.join(self.available())}")
        return name

    def _model(self, name: str):
        if name not in self._loaded:
            info = self._registry[name]
            if info["kind"] == "keras":
                try:
                    from tensorflow import keras
                except ImportError as e:
                    raise RuntimeError("TensorFlow is required for this model (pip install tensorflow).") from e
                self._loaded[name] = keras.models.load_model(info["path"], compile=False)
            else:
                m = joblib.load(info["path"])
                classes = getattr(m, "classes_", np.arange(len(self.classes)))
                if len(classes) != len(self.classes):
                    raise RuntimeError(f"Model '{name}' has {len(classes)} classes, expected {len(self.classes)}.")
                self._loaded[name] = m
        return self._loaded[name]

    # --------------------------------------------------------------- prediction
    def probabilities(self, name: str, hand: HandResult, img_bgr: np.ndarray) -> np.ndarray | None:
        name = self.resolve(name)
        info, model = self._registry[name], self._model(name)
        if info["kind"] == "keras":
            crop = crop_with_padding(img_bgr, hand.bbox, 0.25)
            if crop.size == 0:
                return None
            return np.asarray(model.predict(preprocess_for_cnn(crop, info["size"])[None], verbose=0)[0])
        feats = landmarks_to_features(hand.landmarks_px)
        if feats is None:
            return None
        proba = model.predict_proba(self.scaler.transform(feats[None]))[0]
        full = np.zeros(len(self.classes))
        full[np.asarray(model.classes_, dtype=int)] = proba
        return full

    def classify_hands(self, img_bgr: np.ndarray, hands: list[HandResult], name: str | None = None
                       ) -> list[HandPrediction]:
        name = self.resolve(name)
        thr = float(self.settings.get("min_prediction_confidence", 0.5))
        out = []
        for h in hands:
            p = self.probabilities(name, h, img_bgr)
            if p is None:
                out.append(HandPrediction(h, "Unknown", 0.0, "Unknown", {}))
                continue
            i = int(p.argmax())
            raw, conf = self.classes[i], float(p[i])
            out.append(HandPrediction(h, raw if conf >= thr else "Unknown", conf, raw,
                                      {c: float(v) for c, v in zip(self.classes, p)}))
        return out

    def _image_detector(self) -> HandDetector:
        if self._detector is None:
            self._detector = HandDetector(mode="image", max_hands=2,
                                          mirrored_input=bool(self.settings.get("mirrored_input", False)))
        return self._detector

    def predict_image(self, img_bgr: np.ndarray, name: str | None = None) -> ImagePrediction:
        name = self.resolve(name)
        t0 = time.perf_counter()
        with self._lock:                                  # one MediaPipe detector, serialise access
            hands = self._image_detector().detect(img_bgr)
        preds = self.classify_hands(img_bgr, hands, name)
        labels = [f"{p.label} {p.confidence:.0%}" for p in preds]
        annotated = draw_hands(img_bgr, hands, labels)
        return ImagePrediction(preds, annotated, time.perf_counter() - t0, name)

    def close(self) -> None:
        if self._detector is not None:
            self._detector.close()
            self._detector = None
