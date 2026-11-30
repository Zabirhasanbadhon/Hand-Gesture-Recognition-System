"""Standalone training engine.

    python training_model.py                       # defaults from settings.json / utils/config.py
    python training_model.py --help                # all options

Workflow: environment check -> dataset check/download -> MediaPipe landmark extraction ->
subject-disjoint split -> train models -> validate/evaluate -> save models + reports.
Everything that is already done (downloaded images, extracted landmarks, trained models with
identical data and parameters) is reused instead of repeated.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from utils import config                                              # noqa: E402
from utils.helpers import (emit_progress, get_logger, human_time, now_iso, stable_hash,   # noqa: E402
                           system_summary)

REQUIRED = {"numpy": "numpy", "pandas": "pandas", "cv2": "opencv-contrib-python", "mediapipe": "mediapipe",
            "sklearn": "scikit-learn", "joblib": "joblib", "requests": "requests", "tqdm": "tqdm",
            "matplotlib": "matplotlib", "seaborn": "seaborn", "PIL": "Pillow"}
OPTIONAL = {"tensorflow": "tensorflow (deep-learning models)", "kaggle": "kaggle (Leap dataset)",
            "reportlab": "reportlab (PDF reports)"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train hand-gesture classifiers from MediaPipe landmarks.")
    p.add_argument("--datasets", nargs="+", choices=["hagrid", "leap"], help="datasets to use (default: settings)")
    p.add_argument("--hagrid-source", choices=["per_class", "hagrid_512"], help="where HaGRID images are read from")
    p.add_argument("--classes", help="comma-separated gesture names, e.g. \"Open Palm,Closed Fist,Thumbs Up\"")
    p.add_argument("--models", nargs="+",
                   choices=["random_forest", "svm", "knn", "decision_tree", "mlp", "cnn", "mobilenet", "lstm", "cnn1d"],
                   help="static: random_forest svm knn decision_tree mlp | image (needs TensorFlow): cnn mobilenet | "
                        "dynamic (needs clips in dataset/sequences/): lstm cnn1d")
    p.add_argument("--samples-train", type=int, help="images per class for training")
    p.add_argument("--samples-val", type=int, help="images per class for validation")
    p.add_argument("--samples-test", type=int, help="images per class for testing")
    p.add_argument("--workers", type=int, help="landmark-extraction processes (default: CPU count - 1, max 8)")
    p.add_argument("--offline", action="store_true", help="never touch the network; use the existing manifest")
    p.add_argument("--force-download", action="store_true", help="re-run dataset preparation checks")
    p.add_argument("--force-extract", action="store_true", help="re-extract all landmarks")
    p.add_argument("--force-train", action="store_true", help="retrain even if nothing changed")
    return p.parse_args(argv)


def apply_overrides(settings: dict, a) -> dict:
    if a.datasets: settings["datasets"] = a.datasets
    if a.hagrid_source: settings["hagrid_source"] = a.hagrid_source
    if a.classes: settings["gesture_classes"] = [c.strip() for c in a.classes.split(",") if c.strip()]
    if a.models: settings["models"] = a.models
    for k, v in (("train", a.samples_train), ("val", a.samples_val), ("test", a.samples_test)):
        if v: settings["samples_per_class"][k] = v
    return settings


# --------------------------------------------------------------------------
def validate_environment(log) -> None:
    log("STEP 1/8  Environment validation")
    missing = [pip for mod, pip in REQUIRED.items() if importlib.util.find_spec(mod) is None]
    if missing:
        log("ERROR: missing required packages: " + ", ".join(missing))
        log("Install them with:  pip install -r requirements.txt")
        sys.exit(2)
    sysinfo = system_summary()
    log(f"  Python {sysinfo['python']} | {sysinfo['platform']} | {sysinfo['cpu_count']} CPU threads")
    mem = sysinfo["free_memory_gb"]
    if mem is not None:
        log(f"  Free memory: {mem:.1f} GB" + ("  (WARNING: low - training may be slow)" if mem < 2 else ""))
    for mod, label in OPTIONAL.items():
        log(f"  Optional {label}: {'found' if importlib.util.find_spec(mod) else 'not installed'}")
    if importlib.util.find_spec("tensorflow"):
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        try:
            import tensorflow as tf
            gpus = tf.config.list_physical_devices("GPU")
            log(f"  TensorFlow {tf.__version__}: {len(gpus)} GPU(s) available" + ("" if gpus else " (CPU mode)"))
        except Exception as e:                                           # noqa: BLE001
            log(f"  TensorFlow is installed but failed to load: {e}")
    log("  Note: the classical models trained here (scikit-learn) always run on CPU.")
    config.ensure_dirs()
    log("  Directories ready.")


def split_arrays(df, scaler_fit: bool, settings: dict, log):
    """Build feature matrices per split from raw landmarks; mirror-augment TRAIN only."""
    import numpy as np
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from src.feature_engineering import build_feature_matrix
    from src.landmark_extraction import LM_COLS

    classes = sorted(df["label"].unique())
    le = LabelEncoder().fit(classes)
    out, groups, rows = {}, {}, {}
    for split in ("train", "val", "test"):
        sub = df[df["split"] == split]
        raw = sub[LM_COLS].to_numpy(dtype=np.float64)
        X, ok = build_feature_matrix(raw)
        y = le.transform(sub["label"].to_numpy()[ok])
        g = sub["group"].to_numpy()[ok]
        if split == "train" and settings["mirror_augmentation"]:
            Xm, okm = build_feature_matrix(raw[ok], mirror=True)
            X, y, g = np.vstack([X, Xm]), np.concatenate([y, y[okm]]), np.concatenate([g, g[okm]])
        out[split], groups[split] = (X, y), g
        rows[split] = sub[ok].reset_index(drop=True)
        counts = np.bincount(y, minlength=len(classes)) if len(y) else np.zeros(len(classes), int)
        log(f"  {split:5s}: {len(y):5d} samples | per-class min/max = {counts.min()}/{counts.max()}")
        if split != "train" and (counts == 0).any():
            empty = [classes[i] for i in np.where(counts == 0)[0]]
            raise RuntimeError(f"Split '{split}' has no samples for: {empty}. Increase --samples-{split} or "
                               "choose different classes/datasets.")
        if split == "train" and counts.min() < settings["min_samples_per_class"]:
            raise RuntimeError("Too few training samples for some class (landmark detection may have failed "
                               f"often): {dict(zip(classes, counts.tolist()))}")
    overlap = (set(groups["train"]) & set(groups["val"])) | (set(groups["train"]) & set(groups["test"])) \
        | (set(groups["val"]) & set(groups["test"]))
    log(f"  Subject leakage check: {len(overlap)} subject(s) shared between splits"
        + ("  <-- WARNING" if overlap else "  (OK)"))
    scaler = StandardScaler().fit(out["train"][0])
    data = {"n_classes": len(classes), "groups_train": groups["train"]}
    for split in ("train", "val", "test"):
        data[f"X_{split}"] = scaler.transform(out[split][0])
        data[f"y_{split}"] = out[split][1]
    return data, scaler, le, classes, rows


def run_static(args, settings, log, logger, static_models, t_start):
    """Steps 2-8 for landmark-based sklearn models and optional CNN/MobileNetV2."""
    # ---- steps 2-3: dataset + landmarks -----------------------------------------------
    from src import dataset_manager
    from src.dataset_downloader import DatasetDownloadError
    from src.landmark_extraction import extract_landmarks
    log("STEP 2/8  Dataset check / download")
    emit_progress(3, "Checking dataset")
    import pandas as pd
    if args.offline:
        if not dataset_manager.MANIFEST_CSV.exists():
            raise RuntimeError("--offline needs an existing dataset/processed/manifest.csv")
        manifest = pd.read_csv(dataset_manager.MANIFEST_CSV)
        manifest = manifest[[(config.ROOT / p).exists() for p in manifest["path"]]].reset_index(drop=True)
    else:
        manifest = dataset_manager.prepare_datasets(settings, log, emit_progress, force=args.force_download)
    used_datasets = sorted(manifest["dataset"].unique())
    class_counts = dataset_manager.detect_classes(manifest)
    log("  Classes found: " + ", ".join(f"{c} ({n})" for c, n in class_counts.items()))

    log("STEP 3/8  Dataset preparation (MediaPipe landmark extraction)")
    emit_progress(35, "Extracting landmarks")
    df = extract_landmarks(manifest, settings, workers=args.workers, force=args.force_extract,
                           log=log, progress=emit_progress)
    if df.empty:
        raise RuntimeError("No hand landmarks could be extracted from any image.")
    df.drop(columns=[c for c in df.columns if c.startswith(("x", "y", "z")) and c[1:].isdigit()]
            ).to_csv(config.LANDMARKS_DIR / "landmark_index.csv", index=False)

    # ---- step 4: split + features ------------------------------------------------------
    log("STEP 4/8  Dataset splitting and feature generation (subject-disjoint official splits)")
    emit_progress(57, "Building features")
    data, scaler, le, classes, rows = split_arrays(df, True, settings, log)
    log(f"  {len(classes)} classes: {', '.join(classes)}")

    from src.feature_engineering import FEATURE_VERSION, N_FEATURES
    from src.landmark_extraction import extraction_config
    data_sig = stable_hash({
        "rows": sorted(zip(df["path"], df["label"], df["split"])), "feat": FEATURE_VERSION,
        "extract": extraction_config(settings), "mirror": settings["mirror_augmentation"]})

    # ---- steps 5-7: train, evaluate, save -----------------------------------------------
    log("STEP 5/8  Model training")
    from src import model_training
    prior = {}
    meta_path = config.MODELS_DIR / "model_metadata.json"
    if meta_path.exists():
        try: prior = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError): prior = {}
    results = model_training.train_models(data, [m for m in static_models if m in model_training.SKLEARN_MODELS],
                                          settings["random_state"], args.force_train, prior, data_sig, log,
                                          emit_progress)
    deep = [m for m in static_models if m in model_training.DEEP_MODELS]
    if deep:
        results.update(model_training.train_image_models(deep, data, rows, le, settings["random_state"],
                                                         settings["mirror_augmentation"], args.force_train, prior,
                                                         data_sig, log, emit_progress))
    log("STEP 6/8  Model evaluation (selection uses the validation split only)")
    best = model_training.select_best(results)
    log(f"  Best model by validation accuracy: {best}")

    log("STEP 7/8  Saving models")
    emit_progress(88, "Saving models")
    meta = model_training.save_artifacts(results, best, scaler, le, {
        "feature_version": FEATURE_VERSION, "n_features": N_FEATURES, "data_signature": data_sig,
        "mirror_augmentation": settings["mirror_augmentation"],
        "landmark_extraction": extraction_config(settings),
        "datasets": used_datasets, "hagrid_source": settings["hagrid_source"],
        "samples": {s: int(len(data[f"y_{s}"])) for s in ("train", "val", "test")},
        "n_images_in_manifest": int(len(manifest)), "n_landmark_sets": int(len(df)),
        "preprocessing": {"scaler": "StandardScaler fitted on training split", "normalisation":
                          "wrist-centred, divided by wrist->middle-MCP distance"}})

    log("STEP 8/8  Reports")
    emit_progress(92, "Writing reports")
    from src.model_evaluation import save_training_reports
    out_dir = config.TRAINING_REPORT_DIR
    paths = save_training_reports(results, best, classes, data["y_val"], data["y_test"], out_dir)

    duration = time.perf_counter() - t_start
    summary = {
        "finished": now_iso(), "datasets": used_datasets, "n_images": int(len(manifest)),
        "n_landmark_sets": int(len(df)), "n_classes": len(classes), "classes": classes,
        "models_trained": list(results), "best_model": best,
        "best_validation_accuracy": results[best]["val"]["accuracy"],
        "best_test_accuracy": results[best]["test"]["accuracy"], "duration_s": duration}
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = ["", "=" * 70, "TRAINING SUMMARY", "=" * 70,
             f"Dataset(s)               : {', '.join(used_datasets)}",
             f"Images used              : {len(manifest)}",
             f"Landmark sets extracted  : {len(df)}  ({N_FEATURES} features each)",
             f"Gesture classes          : {len(classes)}",
             f"Models trained           : {', '.join(results)}",
             f"Best model (validation)  : {best}",
             f"Validation accuracy      : {results[best]['val']['accuracy']:.4f}",
             f"Test accuracy (reported) : {results[best]['test']['accuracy']:.4f}",
             f"Training duration        : {human_time(duration)}", "=" * 70,
             f"Models saved in   : {config.MODELS_DIR}", f"Reports saved in  : {out_dir}"]
    for ln in lines:
        log(ln)
    for h in logger.handlers:
        h.flush()
    shutil.copyfile(config.LOGS_DIR / "training_log.txt", out_dir / "training_log.txt")

    return summary


def run_dynamic(args, settings, log, dynamic_models):
    from src import movement_analysis
    log("DYNAMIC GESTURES  LSTM / 1D-CNN on landmark sequences")
    emit_progress(5, "Preparing sequences")
    movement_analysis.train_dynamic_models(dynamic_models, settings, log, emit_progress)


def main(argv=None) -> int:
    t_start = time.perf_counter()
    args = parse_args(argv)
    config.ensure_dirs()
    logger = get_logger("training", config.LOGS_DIR / "training_log.txt")
    log = logger.info
    settings = apply_overrides(config.load_settings(), args)
    static_models = [m for m in settings["models"] if m not in ("lstm", "cnn1d")]
    dynamic_models = [m for m in settings["models"] if m in ("lstm", "cnn1d")]
    log("=" * 70)
    log("Hand Gesture Recognition - training run started " + now_iso())
    log("=" * 70)
    from src.dataset_downloader import DatasetDownloadError
    rc = 0
    try:
        emit_progress(1, "Validating environment")
        validate_environment(log)
        if static_models:
            run_static(args, settings, log, logger, static_models, t_start)
        if dynamic_models:
            from src.movement_analysis import DynamicDataError
            try:
                run_dynamic(args, settings, log, dynamic_models)
            except DynamicDataError as e:
                log("DYNAMIC TRAINING SKIPPED: " + str(e))
                rc = 4 if not static_models else rc
        for h in logger.handlers:
            h.flush()
        try:
            from database import database as db
            db.sync_training_artifacts()
        except Exception as e:                                           # noqa: BLE001
            log(f"(database sync skipped: {e})")
        shutil.copyfile(config.LOGS_DIR / "training_log.txt", config.TRAINING_REPORT_DIR / "training_log.txt")
        emit_progress(100 if rc == 0 else 0, "Training complete" if rc == 0 else "Finished with warnings")
        return rc

    except DatasetDownloadError as e:
        log("DATASET ERROR: " + str(e))
        emit_progress(0, "Dataset download failed")
        return 3
    except Exception as e:                                               # noqa: BLE001
        log(f"TRAINING FAILED: {type(e).__name__}: {e}")
        log(traceback.format_exc())
        emit_progress(0, "Training failed")
        return 1


if __name__ == "__main__":
    multiprocessing.freeze_support()          # required for Windows + multiprocessing
    sys.exit(main())
