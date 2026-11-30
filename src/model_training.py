"""Classical ML training for static gestures (landmark features).

Probabilities: SVM and Decision Tree are wrapped in CalibratedClassifierCV (sigmoid) fitted with
subject-grouped cross-validation, because raw SVM margins / fully grown trees are not probabilities.
Random Forest, KNN and MLP expose native probabilities; their quality is *measured* on the
validation set (log-loss and expected calibration error are reported for every model).
Model selection uses the validation split only; the test split is reported but never used to choose.
"""
from __future__ import annotations

import os
import platform
import shutil
import time
from typing import Callable

import joblib
import numpy as np
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.model_evaluation import compute_metrics
from utils import config
from utils.helpers import now_iso, stable_hash

SKLEARN_MODELS = ["random_forest", "svm", "knn", "decision_tree", "mlp"]
DEEP_MODELS = ["cnn", "mobilenet"]
AVAILABLE_MODELS = SKLEARN_MODELS + DEEP_MODELS
DISPLAY_NAMES = {"random_forest": "Random Forest", "svm": "SVM (RBF, calibrated)", "knn": "K-Nearest Neighbors",
                 "decision_tree": "Decision Tree (calibrated)", "mlp": "MLP", "cnn": "CNN (hand crop)", "mobilenet": "MobileNetV2 (transfer)"}


def calibration_splits(X, y, groups, n_splits: int = 3):
    """Subject-grouped CV folds in which every class is present in every training fold."""
    n_groups = len(np.unique(groups))
    if n_groups >= n_splits:
        splits = list(GroupKFold(n_splits=n_splits).split(X, y, groups))
        if all(len(np.unique(y[tr])) == len(np.unique(y)) and len(np.unique(y[te])) == len(np.unique(y))
               for tr, te in splits):
            return splits
    return list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0).split(X, y))


def make_estimator(name: str, seed: int, cv_splits):
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
    if name == "svm":
        return CalibratedClassifierCV(SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced"),
                                      method="sigmoid", cv=cv_splits)
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=-1)
    if name == "decision_tree":
        return CalibratedClassifierCV(
            DecisionTreeClassifier(max_depth=18, min_samples_leaf=3, class_weight="balanced", random_state=seed),
            method="sigmoid", cv=cv_splits)
    if name == "mlp":
        return MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-3, max_iter=400, random_state=seed)
    raise ValueError(f"Unknown model '{name}'. Available: {AVAILABLE_MODELS}")


def _save_verified(estimator, path, X_check: np.ndarray) -> None:
    """Atomically write a model, reload it, and confirm identical predictions. Never leaves a bad file."""
    tmp = path.with_suffix(".tmp")
    try:
        joblib.dump(estimator, tmp)
        reloaded = joblib.load(tmp)
        if not np.array_equal(reloaded.predict(X_check), estimator.predict(X_check)):
            raise RuntimeError("reloaded model predictions differ from the in-memory model")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _evaluate(est, X, y, n_classes):
    t = time.perf_counter()
    proba = est.predict_proba(X)
    ms = (time.perf_counter() - t) * 1000 / max(len(X), 1)
    pred = proba.argmax(axis=1)
    return compute_metrics(y, pred, proba, n_classes), pred, ms


def train_models(data: dict, model_names: list[str], seed: int, force: bool, prior_meta: dict,
                 data_sig: str, log: Callable[[str], None],
                 progress: Callable[[float, str], None] = lambda p, m: None) -> dict:
    """Train/evaluate/save each requested model. ``data`` holds scaled X_*, y_*, groups_train, n_classes."""
    n_classes = data["n_classes"]
    cv_splits = calibration_splits(data["X_train"], data["y_train"], data["groups_train"])
    results: dict[str, dict] = {}
    for i, name in enumerate(model_names):
        progress(65 + 20 * i / len(model_names), f"Training {DISPLAY_NAMES.get(name, name)}")
        path = config.MODELS_DIR / f"{name}.pkl"
        est = make_estimator(name, seed, cv_splits)
        sig = stable_hash({"data": data_sig, "name": name, "params": repr(est.get_params(deep=False)),
                           "sklearn": sklearn.__version__, "seed": seed})
        prev = prior_meta.get("models", {}).get(name, {})
        reused = False
        if not force and path.exists() and prev.get("signature") == sig:
            try:
                est = joblib.load(path)
                train_time = prev["train_time_s"]
                reused = True
                log(f"[{name}] unchanged data/parameters - reusing saved model")
            except Exception as e:                                    # noqa: BLE001
                log(f"[{name}] saved model could not be loaded ({e}); retraining")
        if not reused:
            log(f"[{name}] training on {len(data['X_train'])} samples ...")
            try:
                t0 = time.perf_counter()
                est.fit(data["X_train"], data["y_train"])
                train_time = time.perf_counter() - t0
                _save_verified(est, path, data["X_val"][:25])
            except Exception as e:                                    # noqa: BLE001
                log(f"[{name}] FAILED: {type(e).__name__}: {e}  (model not saved)")
                continue
        val_m, val_pred, ms = _evaluate(est, data["X_val"], data["y_val"], n_classes)
        test_m, test_pred, _ = _evaluate(est, data["X_test"], data["y_test"], n_classes)
        log(f"[{name}] val acc={val_m['accuracy']:.4f} f1={val_m['f1_macro']:.4f} ece={val_m['ece']:.3f} | "
            f"train {train_time:.1f}s | {ms:.3f} ms/sample")
        results[name] = {"estimator": est, "signature": sig, "val": val_m, "test": test_m,
                         "val_pred": val_pred, "test_pred": test_pred, "train_time_s": float(train_time),
                         "predict_ms": float(ms), "reused": reused, "file": path.name, "kind": "sklearn",
                         "params": repr(est.get_params(deep=False))[:600]}
    return results


def select_best(results: dict) -> str:
    """Best = highest VALIDATION accuracy; ties broken by validation macro-F1. Test data is never used."""
    if not results:
        raise RuntimeError("No model trained successfully - cannot select a best model.")
    return max(results, key=lambda n: (results[n]["val"]["accuracy"], results[n]["val"]["f1_macro"]))


def save_artifacts(results: dict, best: str, scaler, label_encoder, meta_extra: dict) -> dict:
    """Write best_model.pkl, scaler.pkl, label_encoder.pkl and model_metadata.json (only after success).

    best_model.pkl is the best landmark-based scikit-learn model; if a Keras model is the overall best it is
    additionally copied to best_model.keras. metadata['best_model'] always names the overall best.
    """
    import json
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, config.MODELS_DIR / "scaler.pkl")
    joblib.dump(label_encoder, config.MODELS_DIR / "label_encoder.pkl")
    key = lambda n: (results[n]["val"]["accuracy"], results[n]["val"]["f1_macro"])             # noqa: E731
    sk = [n for n, r in results.items() if r["kind"] == "sklearn"]
    if sk:
        tmp = config.MODELS_DIR / "best_model.tmp"
        shutil.copyfile(config.MODELS_DIR / results[max(sk, key=key)]["file"], tmp)
        os.replace(tmp, config.MODELS_DIR / "best_model.pkl")
    if results[best]["kind"] == "keras":
        tmp = config.MODELS_DIR / "best_model.tmp.keras"
        shutil.copyfile(config.MODELS_DIR / results[best]["file"], tmp)
        os.replace(tmp, config.MODELS_DIR / "best_model.keras")
    meta = {
        "schema_version": 2, "created": now_iso(),
        "sklearn_version": sklearn.__version__, "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "classes": list(label_encoder.classes_),
        "best_model": {"name": best, "file": results[best]["file"], "kind": results[best]["kind"],
                       "selected_by": "validation accuracy (ties: validation macro-F1)"},
        "models": {n: {"file": r["file"], "kind": r["kind"], "image_size": r.get("image_size"),
                       "signature": r["signature"], "train_time_s": r["train_time_s"],
                       "predict_ms_per_sample": r["predict_ms"], "validation": r["val"], "test": r["test"],
                       "reused": r["reused"], "params": r["params"]} for n, r in results.items()},
    }
    meta.update(meta_extra)
    (config.MODELS_DIR / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


# ======================================================================================
# Deep image models (optional; need TensorFlow). They classify the cropped hand image.
# ======================================================================================
IMAGE_SIZE = 128


def build_crops(df, size: int = IMAGE_SIZE, flip: bool = False) -> np.ndarray:
    """uint8 (N,size,size,3) RGB hand crops, located from the stored MediaPipe landmarks."""
    from src.landmark_extraction import LM_COLS
    from src.preprocessing import crop_with_padding, preprocess_for_cnn, read_image_bgr
    out = np.zeros((len(df), size, size, 3), np.uint8)
    for i, (rel, row) in enumerate(zip(df["path"], df[LM_COLS].to_numpy(dtype=np.float64))):
        img = read_image_bgr(config.ROOT / rel)
        pts = row.reshape(21, 3)
        crop = crop_with_padding(img, (int(pts[:, 0].min()), int(pts[:, 1].min()),
                                       int(pts[:, 0].max()), int(pts[:, 1].max())), 0.25)
        if crop.size == 0:
            crop = img
        if flip:
            crop = np.ascontiguousarray(crop[:, ::-1])
        out[i] = preprocess_for_cnn(crop, size).astype(np.uint8)
    return out


def _keras_model(name: str, n_classes: int, size: int):
    from tensorflow import keras
    L = keras.layers
    inp = keras.Input((size, size, 3))
    x = L.RandomRotation(0.06)(inp); x = L.RandomZoom(0.1)(x); x = L.RandomContrast(0.15)(x)   # training only
    if name == "cnn":
        x = L.Rescaling(1 / 255.0)(x)
        for f in (32, 64, 128):
            x = L.Conv2D(f, 3, padding="same", use_bias=False)(x); x = L.BatchNormalization()(x)
            x = L.ReLU()(x); x = L.MaxPooling2D()(x)
        x = L.Conv2D(128, 3, padding="same", activation="relu")(x)
        x = L.GlobalAveragePooling2D()(x); x = L.Dropout(0.4)(x)
        base = None
    else:
        base = keras.applications.MobileNetV2(input_shape=(size, size, 3), include_top=False, weights="imagenet")
        base.trainable = False
        x = L.Rescaling(1 / 127.5, offset=-1.0)(x)
        x = base(x, training=False)
        x = L.GlobalAveragePooling2D()(x); x = L.Dropout(0.3)(x)
    model = keras.Model(inp, L.Dense(n_classes, activation="softmax")(x))
    return model, base


def train_image_models(names: list[str], data: dict, rows: dict, label_encoder, seed: int, mirror: bool,
                       force: bool, prior_meta: dict, data_sig: str, log, progress=lambda p, m: None) -> dict:
    """Train CNN / MobileNetV2 on hand crops. Uses exactly the same rows/splits as the landmark models."""
    try:
        import tensorflow as tf
        from tensorflow import keras
    except ImportError:
        log("[deep] TensorFlow is not installed - skipping " + ", ".join(names) + "  (pip install tensorflow)")
        return {}
    keras.utils.set_random_seed(seed)
    n_classes = data["n_classes"]
    log(f"[deep] extracting {IMAGE_SIZE}x{IMAGE_SIZE} hand crops ...")
    Xtr = build_crops(rows["train"]); ytr = label_encoder.transform(rows["train"]["label"])
    if mirror:
        Xtr = np.concatenate([Xtr, build_crops(rows["train"], flip=True)]); ytr = np.concatenate([ytr, ytr])
    Xva, Xte = build_crops(rows["val"]), build_crops(rows["test"])
    yva, yte = data["y_val"], data["y_test"]
    results = {}
    for i, name in enumerate(names):
        progress(80 + 6 * i / len(names), f"Training {DISPLAY_NAMES[name]}")
        path = config.MODELS_DIR / f"{name}_model.keras"
        sig = stable_hash({"data": data_sig, "name": name, "tf": tf.__version__, "size": IMAGE_SIZE, "seed": seed, "v": 1})
        prev = prior_meta.get("models", {}).get(name, {})
        model, reused, train_time = None, False, 0.0
        if not force and path.exists() and prev.get("signature") == sig:
            try:
                model = keras.models.load_model(path, compile=False)
                train_time, reused = prev["train_time_s"], True
                log(f"[{name}] unchanged data/parameters - reusing saved model")
            except Exception as e:                                          # noqa: BLE001
                log(f"[{name}] saved model could not be loaded ({e}); retraining")
        if model is None:
            try:
                model, base = _keras_model(name, n_classes, IMAGE_SIZE)
            except Exception as e:                                          # noqa: BLE001
                log(f"[{name}] could not be built: {type(e).__name__}: {e}"
                    + ("  (MobileNetV2 needs to download ImageNet weights - check your internet connection)"
                       if name == "mobilenet" else ""))
                continue
            cbs = [keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True),
                   keras.callbacks.ReduceLROnPlateau(patience=2, factor=.5)]
            log(f"[{name}] training on {len(Xtr)} crops ...")
            t0 = time.perf_counter()
            model.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
            model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=25 if name == "cnn" else 8, batch_size=32,
                      callbacks=cbs, verbose=2)
            if base is not None:                                           # fine-tune the top of MobileNetV2
                base.trainable = True
                for layer in base.layers[:-40]:
                    layer.trainable = False
                model.compile(keras.optimizers.Adam(1e-5), "sparse_categorical_crossentropy", metrics=["accuracy"])
                model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=6, batch_size=32, callbacks=cbs[:1], verbose=2)
            train_time = time.perf_counter() - t0
            tmp = path.with_name(path.stem + ".tmp.keras")
            model.save(tmp)
            chk = keras.models.load_model(tmp, compile=False)
            if not np.allclose(chk.predict(Xva[:8], verbose=0), model.predict(Xva[:8], verbose=0), atol=1e-4):
                tmp.unlink(missing_ok=True)
                log(f"[{name}] saved model failed the reload check - NOT saved")
                continue
            os.replace(tmp, path)
        t = time.perf_counter()
        pv = model.predict(Xva, batch_size=64, verbose=0)
        ms = (time.perf_counter() - t) * 1000 / max(len(Xva), 1)
        pt = model.predict(Xte, batch_size=64, verbose=0)
        val_m, test_m = compute_metrics(yva, pv.argmax(1), pv, n_classes), compute_metrics(yte, pt.argmax(1), pt, n_classes)
        log(f"[{name}] val acc={val_m['accuracy']:.4f} f1={val_m['f1_macro']:.4f} ece={val_m['ece']:.3f} | "
            f"train {train_time:.1f}s | {ms:.2f} ms/sample")
        results[name] = {"estimator": None, "signature": sig, "val": val_m, "test": test_m,
                         "val_pred": pv.argmax(1), "test_pred": pt.argmax(1), "train_time_s": float(train_time),
                         "predict_ms": float(ms), "reused": reused, "file": path.name, "kind": "keras",
                         "image_size": IMAGE_SIZE, "params": f"input {IMAGE_SIZE}x{IMAGE_SIZE}, Adam"}
    return results
