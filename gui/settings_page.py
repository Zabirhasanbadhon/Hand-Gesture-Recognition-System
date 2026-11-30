from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

from gui import components as C
from utils import config


class SettingsPage(C.Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        C.PageHeader(self, "Settings", "Saved to settings.json next to main.py. Training options are chosen on the Model Training page.").pack(anchor="w")
        card = C.Card(self, "Recognition")
        card.pack(anchor="w", pady=14, fill="x")
        s = app.settings
        self.conf = tk.DoubleVar(value=s["min_prediction_confidence"])
        self.mirror = tk.BooleanVar(value=s["mirrored_input"])
        self.skip = tk.IntVar(value=s["video_frame_skip"])
        self.side = tk.IntVar(value=s["video_max_side"])

        def row(label, widget_factory, hint=""):
            r = ttk.Frame(card, style="Card.TFrame")
            r.pack(fill="x", pady=5)
            ttk.Label(r, text=label, style="Card.TLabel", width=34).pack(side="left")
            widget_factory(r).pack(side="left")
            if hint:
                ttk.Label(r, text="  " + hint, style="CardMuted.TLabel").pack(side="left")

        self.conf_lbl = ttk.Label(card, style="CardMuted.TLabel")
        row("Minimum confidence (below = Unknown)", lambda p: ttk.Scale(p, from_=0.1, to=0.95, variable=self.conf, length=240,
                                                                        command=lambda v: self.conf_lbl.config(text=f"{float(v):.2f}")))
        self.conf_lbl.pack(anchor="w")
        self.conf_lbl.config(text=f"{self.conf.get():.2f}")
        row("Images are selfie-mirrored", lambda p: ttk.Checkbutton(p, variable=self.mirror, style="Card.TCheckbutton"),
            "tick only if left/right hand labels look swapped")
        row("Video: process every Nth frame", lambda p: ttk.Spinbox(p, from_=1, to=30, width=6, textvariable=self.skip))
        row("Video: maximum frame side (px)", lambda p: ttk.Spinbox(p, from_=240, to=1920, increment=80, width=6, textvariable=self.side))
        btns = ttk.Frame(self)
        btns.pack(anchor="w", pady=6)
        ttk.Button(btns, text="Save settings", style="Accent.TButton", command=self.save).pack(side="left")
        ttk.Button(btns, text="Reload trained models", command=self.reload).pack(side="left", padx=8)
        ttk.Button(btns, text="Open models folder", command=lambda: C.open_path(config.MODELS_DIR)).pack(side="left")
        ttk.Button(btns, text="Open logs folder", command=lambda: C.open_path(config.LOGS_DIR)).pack(side="left", padx=8)

    def save(self) -> None:
        s = self.app.settings
        s.update(min_prediction_confidence=round(float(self.conf.get()), 2), mirrored_input=bool(self.mirror.get()),
                 video_frame_skip=max(1, int(self.skip.get())), video_max_side=int(self.side.get()))
        config.save_settings(s)
        self.app.reload_models()                    # predictor re-reads settings
        self.app.status.set("Settings saved")
        messagebox.showinfo("Settings", "Settings saved.")

    def reload(self) -> None:
        self.app.reload_models()
        pred = self.app.get_predictor()
        messagebox.showinfo("Models", f"{len(pred.available())} model(s) loaded." if pred.ready else str(pred.error))
