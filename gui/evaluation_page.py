from __future__ import annotations

import json
from tkinter import ttk

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from gui import components as C
from src import analytics
from src.model_evaluation import plot_confusion_matrix
from utils import config


class EvaluationPage(C.Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=1)
        C.PageHeader(self, "Model Evaluation",
                     "Comparison of all successfully trained models. The best model is chosen on the VALIDATION set; "
                     "test results are reported only.").grid(row=0, column=0, sticky="w")
        self.msg = ttk.Label(self, text="", style="Warn.TLabel", wraplength=900)
        self.msg.grid(row=1, column=0, sticky="w", pady=4)
        self.best = ttk.Label(self, text="", style="Muted.TLabel")
        self.best.grid(row=2, column=0, sticky="w")
        self.tabs = ttk.Notebook(self)
        self.tabs.grid(row=3, column=0, sticky="nsew", pady=8)
        t1 = ttk.Frame(self.tabs)
        t1.columnconfigure(0, weight=1)
        t1.rowconfigure(1, weight=1)
        cols = ["Model", "Accuracy", "Precision", "Recall", "F1", "Test acc", "Train s", "ms/sample", "Best"]
        self.table = C.DataTable(t1, cols, [190, 80, 80, 80, 80, 80, 80, 90, 60], height=7)
        self.table.grid(row=0, column=0, sticky="ew")
        self.charts = C.FigureView(t1)
        self.charts.grid(row=1, column=0, sticky="nsew", pady=6)
        self.tabs.add(t1, text="Metrics comparison")
        t2 = ttk.Frame(self.tabs)
        t2.columnconfigure(0, weight=1)
        t2.rowconfigure(1, weight=1)
        top = ttk.Frame(t2)
        top.grid(row=0, column=0, sticky="w", pady=4)
        ttk.Label(top, text="Model:").pack(side="left")
        self.cm_model = ttk.Combobox(top, state="readonly", width=22)
        self.cm_model.pack(side="left", padx=6)
        self.cm_model.bind("<<ComboboxSelected>>", lambda e: self._draw_cm())
        self.cm = C.FigureView(t2)
        self.cm.grid(row=1, column=0, sticky="nsew")
        self.tabs.add(t2, text="Confusion matrices (test set)")
        t3 = ttk.Frame(self.tabs)
        self.dyn_table = C.DataTable(t3, ["Dynamic model", "Val acc", "Val F1", "Test acc", "Train s"], [200, 90, 90, 90, 90], height=4)
        self.dyn_table.pack(fill="x", pady=8)
        self.dyn_note = ttk.Label(t3, text="", style="Muted.TLabel", wraplength=800)
        self.dyn_note.pack(anchor="w")
        self.tabs.add(t3, text="Dynamic gesture models")

    def on_show(self) -> None:
        comp, _, _ = analytics.load_training_tables()
        if comp is None:
            self.msg.config(text="No evaluation results yet. Training must be completed first (Model Training page).")
            self.msg.grid()
            self.table.set_rows([])
            self.charts.clear()
            self.cm.clear()
            self.best.config(text="")
        else:
            self.msg.grid_remove()
            b = comp[comp["is_best"]].iloc[0]
            self.best.config(text=f"Best model by validation accuracy: {b['model']}  "
                                  f"(validation {b['val_accuracy']:.3f}, test {b['test_accuracy']:.3f})")
            self.table.set_rows([(r.model, f"{r.val_accuracy:.3f}", f"{r.val_precision_macro:.3f}", f"{r.val_recall_macro:.3f}",
                                  f"{r.val_f1_macro:.3f}", f"{r.test_accuracy:.3f}", f"{r.train_time_s:.1f}",
                                  f"{r.predict_ms_per_sample:.3f}", "BEST" if r.is_best else "") for r in comp.itertuples()],
                                ["best" if x else "" for x in comp["is_best"]])
            self.charts.draw(analytics.metrics_figure(comp, analytics.LIGHT, size=(11, 5.4)))
            self.cm_model.config(values=list(comp["model"]))
            if not self.cm_model.get() in list(comp["model"]):
                self.cm_model.set(b["model"])
            self._draw_cm()
        f = config.TRAINING_REPORT_DIR / "dynamic_results.csv"
        if f.exists():
            d = pd.read_csv(f)
            self.dyn_table.set_rows([(r.model, f"{r.val_accuracy:.3f}", f"{r.val_f1_macro:.3f}", f"{r.test_accuracy:.3f}",
                                      f"{r.train_time_s:.0f}") for r in d.itertuples()])
            self.dyn_note.config(text="Confusion matrices: reports/training/dynamic_confusion_<model>.png")
        else:
            self.dyn_table.set_rows([])
            self.dyn_note.config(text="Dynamic models have not been trained (needs clips in dataset/sequences/).")

    def _draw_cm(self) -> None:
        name = self.cm_model.get()
        f = config.TRAINING_REPORT_DIR / "confusion" / f"{name}.npy"
        meta = config.MODELS_DIR / "model_metadata.json"
        if not (name and f.exists() and meta.exists()):
            self.cm.clear()
            return
        labels = json.loads(meta.read_text(encoding="utf-8"))["classes"]
        fig = Figure(figsize=(8, 6), dpi=100)
        plot_confusion_matrix(np.load(f), labels, f"{name} - confusion matrix (test set, row-normalised)", ax=fig.subplots())
        fig.tight_layout()
        self.cm.draw(fig)

    def on_models_changed(self) -> None:
        self.on_show()
