"""Matplotlib figure builders shared by the dashboard, analytics page and PDF reports."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from src.model_evaluation import plot_confusion_matrix
from utils import config

DARK = {"fig": "#2b2d31", "ax": "#2b2d31", "fg": "#e6e6e6", "grid": "#44464c", "accent": "#4f9dff"}
LIGHT = {"fig": "white", "ax": "white", "fg": "#222222", "grid": "#dddddd", "accent": "#2f6fd0"}


def _style(fig: Figure, ax, theme: dict):
    fig.patch.set_facecolor(theme["fig"])
    for a in np.atleast_1d(ax).ravel():
        a.set_facecolor(theme["ax"])
        a.tick_params(colors=theme["fg"], labelsize=8)
        a.xaxis.label.set_color(theme["fg"]); a.yaxis.label.set_color(theme["fg"]); a.title.set_color(theme["fg"])
        for s in a.spines.values():
            s.set_color(theme["grid"])
        a.grid(color=theme["grid"], alpha=.4, linewidth=.6)
        a.set_axisbelow(True)


def _empty(ax, theme, msg):
    ax.text(.5, .5, msg, ha="center", va="center", color=theme["fg"], fontsize=9, transform=ax.transAxes)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)


def gesture_distribution(ax, df: pd.DataFrame, theme=DARK):
    ax.set_title("Gesture distribution")
    if df.empty:
        return _empty(ax, theme, "No predictions yet")
    c = df["predicted_gesture"].value_counts().sort_values()
    ax.barh(c.index, c.values, color=theme["accent"])
    ax.set_xlabel("Predictions")


def prediction_frequency(ax, df: pd.DataFrame, theme=DARK):
    ax.set_title("Prediction frequency by model")
    if df.empty:
        return _empty(ax, theme, "No predictions yet")
    c = df.groupby(["model_name", "input_type"]).size().unstack(fill_value=0)
    c.plot(kind="bar", stacked=True, ax=ax, colormap="tab10", legend=True)
    ax.set_xlabel(""); ax.set_ylabel("Predictions")
    ax.legend(fontsize=7, labelcolor=theme["fg"], facecolor=theme["ax"], edgecolor=theme["grid"])
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")


def daily_activity(ax, df: pd.DataFrame, theme=DARK):
    ax.set_title("Daily prediction activity")
    if df.empty:
        return _empty(ax, theme, "No predictions yet")
    d = pd.to_datetime(df["timestamp"]).dt.date.value_counts().sort_index()
    ax.plot(pd.to_datetime(d.index), d.values, marker="o", color=theme["accent"])
    ax.set_ylabel("Predictions")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")


def model_accuracy(ax, comp: pd.DataFrame | None, theme=DARK):
    ax.set_title("Model accuracy (validation vs test)")
    if comp is None or comp.empty:
        return _empty(ax, theme, "Train models first")
    x = np.arange(len(comp)); w = .38
    ax.bar(x - w / 2, comp["val_accuracy"], w, label="Validation", color=theme["accent"])
    ax.bar(x + w / 2, comp["test_accuracy"], w, label="Test", color="#3ecf8e")
    ax.set_xticks(x); ax.set_xticklabels(comp["model"], rotation=20, ha="right"); ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, labelcolor=theme["fg"], facecolor=theme["ax"], edgecolor=theme["grid"])


def class_performance(ax, cm: np.ndarray | None, labels: list[str] | None, theme=DARK):
    ax.set_title("Per-class F1 (best model, test set)")
    if cm is None:
        return _empty(ax, theme, "Train models first")
    tp = np.diag(cm).astype(float)
    prec = tp / np.maximum(cm.sum(axis=0), 1); rec = tp / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    order = np.argsort(f1)
    ax.barh(np.array(labels)[order], f1[order], color="#e0a030")
    ax.set_xlim(0, 1.05); ax.set_xlabel("F1")


def training_duration(ax, comp: pd.DataFrame | None, theme=DARK):
    ax.set_title("Model training duration")
    if comp is None or comp.empty:
        return _empty(ax, theme, "Train models first")
    ax.bar(comp["model"], comp["train_time_s"], color="#b072e0")
    ax.set_ylabel("seconds"); plt.setp(ax.get_xticklabels(), rotation=20, ha="right")


def load_training_tables():
    """(comparison DataFrame | None, best-model confusion matrix | None, class labels | None)."""
    d = config.TRAINING_REPORT_DIR
    comp = pd.read_csv(d / "model_comparison.csv") if (d / "model_comparison.csv").exists() else None
    cm = labels = None
    meta_f = config.MODELS_DIR / "model_metadata.json"
    if comp is not None and meta_f.exists():
        meta = json.loads(meta_f.read_text(encoding="utf-8"))
        best = meta["best_model"]["name"]
        f = d / "confusion" / f"{best}.npy"
        if f.exists():
            cm, labels = np.load(f), meta["classes"]
    return comp, cm, labels


def analytics_figure(df: pd.DataFrame, theme=DARK, size=(13, 7.5)) -> Figure:
    comp, cm, labels = load_training_tables()
    fig = Figure(figsize=size, dpi=100)
    axes = fig.subplots(2, 3)
    _style(fig, axes, theme)
    gesture_distribution(axes[0, 0], df, theme); prediction_frequency(axes[0, 1], df, theme)
    daily_activity(axes[0, 2], df, theme); model_accuracy(axes[1, 0], comp, theme)
    class_performance(axes[1, 1], cm, labels, theme); training_duration(axes[1, 2], comp, theme)
    fig.tight_layout(pad=1.6)
    return fig


def single_figure(kind: str, df: pd.DataFrame | None = None, theme=LIGHT, size=(7, 3.6)) -> Figure:
    comp, cm, labels = load_training_tables()
    fig = Figure(figsize=size, dpi=120)
    ax = fig.subplots()
    _style(fig, ax, theme)
    df = df if df is not None else pd.DataFrame(columns=["predicted_gesture", "timestamp", "model_name", "input_type"])
    {"gesture_distribution": lambda: gesture_distribution(ax, df, theme),
     "daily_activity": lambda: daily_activity(ax, df, theme),
     "model_accuracy": lambda: model_accuracy(ax, comp, theme),
     "class_performance": lambda: class_performance(ax, cm, labels, theme),
     "training_duration": lambda: training_duration(ax, comp, theme)}[kind]()
    fig.tight_layout()
    return fig


def metrics_figure(comp: pd.DataFrame, theme=LIGHT, size=(12, 6.2)) -> Figure:
    """Accuracy / precision / recall / F1 (validation), training time and prediction time per model."""
    fig = Figure(figsize=size, dpi=100)
    axes = fig.subplots(2, 3)
    _style(fig, axes, theme)
    items = [("val_accuracy", "Accuracy (validation)", "#4f9dff"), ("val_precision_macro", "Precision (validation, macro)", "#3ecf8e"),
             ("val_recall_macro", "Recall (validation, macro)", "#e0a030"), ("val_f1_macro", "F1-score (validation, macro)", "#e5534b"),
             ("train_time_s", "Training time (s)", "#b072e0"), ("predict_ms_per_sample", "Prediction time (ms / sample)", "#5fc3c9")]
    for ax, (col, title, color) in zip(axes.ravel(), items):
        ax.bar(comp["model"], comp[col], color=color)
        ax.set_title(title, fontsize=9)
        if col.startswith("val_"):
            ax.set_ylim(0, 1.05)
            for i, v in enumerate(comp[col]):
                ax.text(i, min(v + .02, 1.0), f"{v:.3f}", ha="center", fontsize=7, color=theme["fg"])
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout(pad=1.5)
    return fig
