"""SQLite persistence: prediction history, training history, model and dataset registries."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd

from utils import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS prediction_history (
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    input_filename TEXT NOT NULL,
    input_type TEXT NOT NULL,              -- image | video | dynamic
    predicted_gesture TEXT NOT NULL,
    confidence REAL,
    model_name TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    processing_duration REAL               -- seconds
);
CREATE TABLE IF NOT EXISTS training_history (
    training_id INTEGER PRIMARY KEY AUTOINCREMENT,
    finished_at TEXT NOT NULL UNIQUE,
    datasets TEXT, n_images INTEGER, n_landmark_sets INTEGER, n_classes INTEGER,
    models_trained TEXT, best_model TEXT, validation_accuracy REAL, test_accuracy REAL,
    duration_s REAL
);
CREATE TABLE IF NOT EXISTS model_registry (
    model_name TEXT PRIMARY KEY, kind TEXT, file TEXT, trained_at TEXT,
    validation_accuracy REAL, validation_f1 REAL, test_accuracy REAL,
    train_time_s REAL, is_best INTEGER
);
CREATE TABLE IF NOT EXISTS dataset_registry (
    dataset_name TEXT PRIMARY KEY, n_images INTEGER, n_classes INTEGER,
    classes TEXT, prepared_at TEXT
);
"""
COLUMNS = {"ID": "prediction_id", "File": "input_filename", "Type": "input_type", "Gesture": "predicted_gesture",
           "Confidence": "confidence", "Model": "model_name", "Time": "timestamp", "Duration (s)": "processing_duration"}


@contextmanager
def connect(path: Path | None = None):
    con = sqlite3.connect(str(path or config.DB_PATH), timeout=15)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db(path: Path | None = None) -> None:
    (path or config.DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    with connect(path) as con:
        con.executescript(SCHEMA)


# ---------------------------------------------------------------- predictions
def add_prediction(filename: str, input_type: str, gesture: str, confidence: float | None, model: str,
                   duration: float | None = None, path: Path | None = None) -> int:
    with connect(path) as con:
        cur = con.execute(
            "INSERT INTO prediction_history (input_filename,input_type,predicted_gesture,confidence,model_name,"
            "timestamp,processing_duration) VALUES (?,?,?,?,?,?,?)",
            (Path(filename).name, input_type, gesture, None if confidence is None else float(confidence), model,
             datetime.now().isoformat(sep=" ", timespec="seconds"), duration))
        return cur.lastrowid


def query_predictions(search: str = "", input_type: str = "", gesture: str = "", model: str = "",
                      sort_by: str = "prediction_id", descending: bool = True, path: Path | None = None) -> pd.DataFrame:
    if sort_by not in COLUMNS.values():
        sort_by = "prediction_id"
    where, args = [], []
    if search:
        where.append("(input_filename LIKE ? OR predicted_gesture LIKE ? OR model_name LIKE ?)")
        args += [f"%{search}%"] * 3
    for col, val in (("input_type", input_type), ("predicted_gesture", gesture), ("model_name", model)):
        if val:
            where.append(f"{col} = ?")
            args.append(val)
    sql = "SELECT * FROM prediction_history" + (" WHERE " + " AND ".join(where) if where else "")
    sql += f" ORDER BY {sort_by} {'DESC' if descending else 'ASC'}"
    with connect(path) as con:
        return pd.read_sql_query(sql, con, params=args)


def delete_predictions(ids: list[int], path: Path | None = None) -> int:
    if not ids:
        return 0
    with connect(path) as con:
        cur = con.executemany("DELETE FROM prediction_history WHERE prediction_id = ?", [(int(i),) for i in ids])
        return cur.rowcount


def distinct_values(column: str, path: Path | None = None) -> list[str]:
    if column not in COLUMNS.values():
        return []
    with connect(path) as con:
        return [r[0] for r in con.execute(f"SELECT DISTINCT {column} FROM prediction_history ORDER BY 1")]


def stats(path: Path | None = None) -> dict:
    with connect(path) as con:
        total = con.execute("SELECT COUNT(*) FROM prediction_history").fetchone()[0]
        img = con.execute("SELECT COUNT(DISTINCT input_filename || timestamp) FROM prediction_history "
                          "WHERE input_type='image'").fetchone()[0]
        vid = con.execute("SELECT COUNT(*) FROM prediction_history WHERE input_type='video'").fetchone()[0]
        last = con.execute("SELECT predicted_gesture, confidence, timestamp FROM prediction_history "
                           "ORDER BY prediction_id DESC LIMIT 1").fetchone()
    return {"total": total, "images": img, "videos": vid, "latest": dict(last) if last else None}


# ------------------------------------------------------- training / registries
def sync_training_artifacts(path: Path | None = None) -> None:
    """Mirror models/model_metadata.json, dynamic metadata and the latest training summary into the DB."""
    init_db(path)
    meta_f = config.MODELS_DIR / "model_metadata.json"
    summ_f = config.TRAINING_REPORT_DIR / "training_summary.json"
    with connect(path) as con:
        if meta_f.exists():
            meta = json.loads(meta_f.read_text(encoding="utf-8"))
            best = meta.get("best_model", {}).get("name")
            con.execute("DELETE FROM model_registry WHERE kind != 'dynamic'")
            for name, m in meta.get("models", {}).items():
                con.execute("INSERT OR REPLACE INTO model_registry VALUES (?,?,?,?,?,?,?,?,?)",
                            (name, m.get("kind", "sklearn"), m["file"], meta.get("created"),
                             m["validation"]["accuracy"], m["validation"]["f1_macro"], m["test"]["accuracy"],
                             m["train_time_s"], int(name == best)))
        dyn_f = config.MODELS_DIR / "dynamic_metadata.json"
        if dyn_f.exists():
            dm = json.loads(dyn_f.read_text(encoding="utf-8"))
            con.execute("DELETE FROM model_registry WHERE kind = 'dynamic'")
            for name, m in dm.get("models", {}).items():
                con.execute("INSERT OR REPLACE INTO model_registry VALUES (?,?,?,?,?,?,?,?,?)",
                            (name, "dynamic", m["file"], dm.get("created"), m["validation"]["accuracy"],
                             m["validation"]["f1_macro"], m["test"]["accuracy"], m["train_time_s"],
                             int(name == dm.get("best_model"))))
        if summ_f.exists():
            s = json.loads(summ_f.read_text(encoding="utf-8"))
            con.execute("INSERT OR IGNORE INTO training_history (finished_at,datasets,n_images,n_landmark_sets,"
                        "n_classes,models_trained,best_model,validation_accuracy,test_accuracy,duration_s) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (s["finished"], ", ".join(s["datasets"]), s["n_images"], s["n_landmark_sets"], s["n_classes"],
                         ", ".join(s["models_trained"]), s["best_model"], s["best_validation_accuracy"],
                         s["best_test_accuracy"], s["duration_s"]))
            for ds in s["datasets"]:
                con.execute("INSERT OR REPLACE INTO dataset_registry VALUES (?,?,?,?,?)",
                            (ds, s["n_images"], s["n_classes"], json.dumps(s["classes"]), s["finished"]))


def table_df(table: str, path: Path | None = None) -> pd.DataFrame:
    if table not in {"prediction_history", "training_history", "model_registry", "dataset_registry"}:
        raise ValueError(table)
    with connect(path) as con:
        return pd.read_sql_query(f"SELECT * FROM {table}", con)
