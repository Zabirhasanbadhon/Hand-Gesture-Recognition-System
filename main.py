"""Hand Gesture Recognition System - desktop application entry point.

Run training first (python training_model.py or the Model Training page), then:  python main.py
"""
from __future__ import annotations

import queue
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from database import database as db                       # noqa: E402
from gui import components as C                           # noqa: E402
from utils import config                                  # noqa: E402

PAGES = [  # key, sidebar label, module, class
    ("dashboard", "Dashboard", "gui.dashboard", "DashboardPage"),
    ("image", "Image Recognition", "gui.image_recognition", "ImageRecognitionPage"),
    ("video", "Video Recognition", "gui.video_recognition", "VideoRecognitionPage"),
    ("gesture", "Gesture Detection", "gui.gesture_detection", "GestureDetectionPage"),
    ("training", "Model Training", "gui.training_page", "TrainingPage"),
    ("evaluation", "Model Evaluation", "gui.evaluation_page", "EvaluationPage"),
    ("history", "Prediction History", "gui.history_page", "HistoryPage"),
    ("analytics", "Analytics", "gui.analytics_page", "AnalyticsPage"),
    ("reports", "Reports", "gui.reports_page", "ReportsPage"),
    ("settings", "Settings", "gui.settings_page", "SettingsPage"),
    ("about", "About", "gui.about_page", "AboutPage"),
]


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Hand Gesture Recognition System")
        self.geometry("1360x840")
        self.minsize(1100, 700)
        C.configure_style(self)
        config.ensure_dirs()
        db.init_db()
        try:
            db.sync_training_artifacts()
        except Exception:                                  # noqa: BLE001  (never block start-up)
            pass
        self.settings = config.load_settings()
        self._predictor = None
        self._dynamic = None
        self._ui_q: queue.Queue = queue.Queue()
        self.pages: dict[str, C.Page] = {}
        self._buttons: dict[str, ttk.Button] = {}
        self.current: str | None = None

        side = tk.Frame(self, bg=C.PANEL, width=220)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        tk.Label(side, text="Gesture\nRecognition", bg=C.PANEL, fg=C.FG, font=("Segoe UI Semibold", 15),
                 justify="left").pack(anchor="w", padx=18, pady=(20, 18))
        for key, label, _, _ in PAGES:
            b = ttk.Button(side, text=label, style="Side.TButton", command=lambda k=key: self.show_page(k))
            b.pack(fill="x")
            self._buttons[key] = b
        self.status = tk.StringVar(value="Ready")
        tk.Label(self, textvariable=self.status, bg=C.BG, fg=C.MUTED, anchor="w", padx=12).pack(side="bottom", fill="x")
        self.content = ttk.Frame(self, padding=(22, 18))
        self.content.pack(side="left", fill="both", expand=True)
        self.content.rowconfigure(0, weight=1)
        self.content.columnconfigure(0, weight=1)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(30, self._pump)
        self.show_page("dashboard")

    # ---- thread-safe UI calls: worker threads must only use post() -------------------
    def post(self, fn, *args) -> None:
        self._ui_q.put((fn, args))

    def _pump(self) -> None:
        try:
            while True:
                fn, args = self._ui_q.get_nowait()
                try:
                    fn(*args)
                except tk.TclError:
                    pass
                except Exception as e:                      # noqa: BLE001
                    self.status.set(f"UI error: {type(e).__name__}: {e}")
        except queue.Empty:
            pass
        self.after(30, self._pump)

    # ---- navigation --------------------------------------------------------------------
    def show_page(self, key: str) -> None:
        if key not in self.pages:
            import importlib
            _, _, mod, cls = next(p for p in PAGES if p[0] == key)
            page = getattr(importlib.import_module(mod), cls)(self.content, self)
            page.grid(row=0, column=0, sticky="nsew")
            self.pages[key] = page
        for k, b in self._buttons.items():
            b.configure(style="SideActive.TButton" if k == key else "Side.TButton")
        self.pages[key].tkraise()
        self.current = key
        self.pages[key].on_show()

    # ---- models ---------------------------------------------------------------------------
    def get_predictor(self):
        if self._predictor is None:
            from src.gesture_prediction import GesturePredictor
            self._predictor = GesturePredictor(self.settings)
        return self._predictor

    def get_dynamic(self):
        if self._dynamic is None:
            from src.movement_analysis import DynamicRecognizer
            self._dynamic = DynamicRecognizer(self.settings)
        return self._dynamic

    def reload_models(self) -> None:
        if self._predictor is not None:
            self._predictor.close()
        self._predictor = self._dynamic = None
        try:
            db.sync_training_artifacts()
        except Exception:                                  # noqa: BLE001
            pass
        for p in self.pages.values():
            p.on_models_changed()

    def model_choices(self) -> list[str]:
        pred = self.get_predictor()
        return ["Best model (auto)"] + (pred.available() if pred.ready else [])

    def _on_close(self) -> None:
        tr = self.pages.get("training")
        if tr is not None and getattr(tr, "is_running", lambda: False)():
            if not messagebox.askyesno("Training in progress", "Training is still running. Stop it and exit?"):
                return
            tr.stop()
        if self._predictor is not None:
            self._predictor.close()
        self.destroy()


def main() -> None:
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)    # crisp text on high-DPI screens
        except Exception:                                    # noqa: BLE001
            pass
    App().mainloop()


if __name__ == "__main__":
    main()
