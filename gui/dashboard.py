from __future__ import annotations

from tkinter import ttk

from database import database as db
from gui import components as C
from src import analytics


class DashboardPage(C.Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=1)
        C.PageHeader(self, "Dashboard", "Overview of your recognition activity and trained models.").grid(
            row=0, column=0, sticky="w")
        self.notice = C.ModelNotice(self, app)
        self.notice.grid(row=1, column=0, sticky="ew", pady=8)
        grid = ttk.Frame(self)
        grid.grid(row=2, column=0, sticky="ew", pady=(6, 12))
        self.cards = {}
        for i, (k, t) in enumerate([("total", "Total predictions"), ("images", "Images processed"),
                                    ("videos", "Videos processed"), ("models", "Trained models"),
                                    ("best", "Best model (validation)"), ("latest", "Latest prediction")]):
            self.cards[k] = C.StatCard(grid, t)
            self.cards[k].grid(row=i // 3, column=i % 3, sticky="nsew", padx=6, pady=6)
            grid.columnconfigure(i % 3, weight=1, uniform="c")
        self.chart = C.FigureView(self)
        self.chart.grid(row=3, column=0, sticky="nsew")

    def on_show(self) -> None:
        st = db.stats()
        pred = self.app.get_predictor()
        self.notice.refresh()
        dyn = self.app.get_dynamic()
        n_static = len(pred.available()) if pred.ready else 0
        n_dyn = len(dyn.available()) if dyn.ready else 0
        self.cards["total"].set(st["total"])
        self.cards["images"].set(st["images"])
        self.cards["videos"].set(st["videos"])
        self.cards["models"].set(n_static + n_dyn, f"{n_static} static, {n_dyn} dynamic")
        if pred.ready:
            m = pred.meta["models"][pred.best_name]
            self.cards["best"].set(pred.best_name, f"validation accuracy {m['validation']['accuracy']:.3f}")
        else:
            self.cards["best"].set("None", "train models first")
        last = st["latest"]
        self.cards["latest"].set(last["predicted_gesture"] if last else "None",
                                 f"{last['confidence']:.0%} at {last['timestamp']}" if last and last["confidence"] is not None
                                 else (last["timestamp"] if last else ""))
        self.chart.draw(analytics.single_figure("gesture_distribution", db.query_predictions(), theme=analytics.DARK,
                                                size=(8, 3.6)))

    def on_models_changed(self) -> None:
        self.on_show()
