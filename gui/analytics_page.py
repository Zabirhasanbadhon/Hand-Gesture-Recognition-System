from __future__ import annotations

from tkinter import filedialog, ttk

from database import database as db
from gui import components as C
from src import analytics
from utils import config


class AnalyticsPage(C.Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)
        self.fig = None
        C.PageHeader(self, "Analytics", "Gesture distribution, prediction frequency, model accuracy, daily activity, "
                     "per-class performance and training duration.").grid(row=0, column=0, sticky="w")
        bar = ttk.Frame(self)
        bar.grid(row=1, column=0, sticky="ew", pady=8)
        ttk.Button(bar, text="Refresh", command=self.on_show).pack(side="left")
        ttk.Button(bar, text="Save charts as PNG...", command=self.save).pack(side="left", padx=8)
        self.view = C.FigureView(self)
        self.view.grid(row=2, column=0, sticky="nsew")

    def on_show(self) -> None:
        self.fig = analytics.analytics_figure(db.query_predictions(), analytics.DARK, size=(12.5, 6.8))
        self.view.draw(self.fig)

    def on_models_changed(self) -> None:
        self.on_show()

    def save(self) -> None:
        if self.fig is None:
            return
        f = filedialog.asksaveasfilename(initialdir=config.REPORTS_DIR, defaultextension=".png", initialfile="analytics.png",
                                         filetypes=[("PNG", "*.png")])
        if f:
            self.fig.savefig(f, dpi=150, facecolor=self.fig.get_facecolor())
            self.app.status.set(f"Saved {f}")
