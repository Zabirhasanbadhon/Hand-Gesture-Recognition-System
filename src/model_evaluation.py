"""Metrics, comparison tables, plots and text reports (Matplotlib + Seaborn)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             log_loss, precision_score, recall_score)

METRIC_KEYS = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "log_loss", "ece"]


def expected_calibration_error(y_true: np.ndarray, proba: np.ndarray, bins: int = 10) -> float:
    """Gap between confidence and accuracy (0 = perfectly calibrated probabilities)."""
    conf, pred = proba.max(axis=1), proba.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray | None, n_classes: int) -> dict:
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "log_loss": float("nan"), "ece": float("nan"),
    }
    if proba is not None:
        p = np.clip(proba, 1e-7, 1)
        p = p / p.sum(axis=1, keepdims=True)
        m["log_loss"] = float(log_loss(y_true, p, labels=list(range(n_classes))))
        m["ece"] = expected_calibration_error(y_true, proba)
    return {k: float(v) for k, v in m.items()}


def plot_confusion_matrix(cm: np.ndarray, labels: list[str], title: str, ax=None, normalize: bool = True):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(9, 7.5))
    data = cm.astype(float)
    if normalize:
        data = data / np.maximum(data.sum(axis=1, keepdims=True), 1)
    sns.heatmap(data, annot=cm if not normalize else np.round(data, 2), fmt="d" if not normalize else "",
                cmap="Blues", xticklabels=labels, yticklabels=labels, cbar=True, ax=ax, linewidths=.4,
                vmin=0, vmax=1 if normalize else None)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    if own:
        fig.tight_layout()
        return fig
    return ax.figure


def plot_model_comparison(comp: pd.DataFrame, title: str = "Model comparison (validation set)"):
    """Grouped bars of accuracy / precision / recall / F1 plus training time."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [2.4, 1]})
    cols = {"val_accuracy": "Accuracy", "val_precision_macro": "Precision", "val_recall_macro": "Recall",
            "val_f1_macro": "F1"}
    long = comp.melt(id_vars="model", value_vars=list(cols), var_name="metric", value_name="score")
    long["metric"] = long["metric"].map(cols)
    sns.barplot(data=long, x="model", y="score", hue="metric", ax=a1, palette="deep")
    a1.set_ylim(0, 1.05); a1.set_title(title); a1.set_xlabel(""); a1.set_ylabel("Score")
    plt.setp(a1.get_xticklabels(), rotation=20, ha="right")
    sns.barplot(data=comp, x="model", y="train_time_s", ax=a2, color="#6c8ebf")
    a2.set_title("Training time (s)"); a2.set_xlabel(""); a2.set_ylabel("seconds")
    plt.setp(a2.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    return fig


def build_comparison(results: dict, best: str) -> pd.DataFrame:
    rows = []
    for name, r in results.items():
        row = {"model": name}
        row.update({f"val_{k}": r["val"][k] for k in METRIC_KEYS})
        row.update({f"test_{k}": r["test"][k] for k in METRIC_KEYS})
        row.update({"train_time_s": r["train_time_s"], "predict_ms_per_sample": r["predict_ms"],
                    "reused_from_previous_run": r.get("reused", False), "is_best": name == best})
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["val_accuracy", "val_f1_macro"], ascending=False).reset_index(drop=True)


def save_training_reports(results: dict, best: str, class_names: list[str], y_val: np.ndarray,
                          y_test: np.ndarray, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    comp = build_comparison(results, best)
    paths = {}
    paths["model_comparison"] = out_dir / "model_comparison.csv"
    comp.to_csv(paths["model_comparison"], index=False)

    long_rows = []
    for name, r in results.items():
        for split in ("val", "test"):
            long_rows.append({"model": name, "split": split, **r[split], "train_time_s": r["train_time_s"],
                              "predict_ms_per_sample": r["predict_ms"]})
    paths["training_results"] = out_dir / "training_results.csv"
    pd.DataFrame(long_rows).to_csv(paths["training_results"], index=False)

    lines = ["CLASSIFICATION REPORTS", "=" * 70,
             f"Best model (selected on VALIDATION accuracy, ties broken by validation macro-F1): {best}", ""]
    labels = list(range(len(class_names)))
    for name in comp["model"]:
        r = results[name]
        for split, y in (("validation", y_val), ("test", y_test)):
            key = "val" if split == "validation" else "test"
            lines += [f"--- {name} / {split}{'  [BEST]' if name == best else ''} ---",
                      classification_report(y, r[f"{key}_pred"], labels=labels, target_names=class_names,
                                            zero_division=0, digits=3), ""]
    paths["classification_report"] = out_dir / "classification_report.txt"
    paths["classification_report"].write_text("\n".join(lines), encoding="utf-8")

    conf_dir = out_dir / "confusion"
    conf_dir.mkdir(exist_ok=True)
    for name, r in results.items():
        np.save(conf_dir / f"{name}.npy", confusion_matrix(y_test, r["test_pred"], labels=labels))
    cm = confusion_matrix(y_test, results[best]["test_pred"], labels=labels)
    fig = plot_confusion_matrix(cm, class_names, f"{best} - confusion matrix (test set, row-normalised)")
    paths["confusion_matrix"] = out_dir / "confusion_matrix.png"
    fig.savefig(paths["confusion_matrix"], dpi=150); plt.close(fig)

    fig = plot_model_comparison(comp)
    paths["model_performance"] = out_dir / "model_performance.png"
    fig.savefig(paths["model_performance"], dpi=150); plt.close(fig)
    return paths
