"""Dynamic gesture page: Waving and Swipe Left/Right/Up/Down from landmark SEQUENCES."""
from __future__ import annotations

import shutil
import threading
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import tkinter as tk

import cv2
from matplotlib.figure import Figure

from database import database as db
from gui import components as C
from src import analytics, movement_analysis as ma
from src.preprocessing import validate_video_file
from src.video_processing import fmt_time
from utils import config

COLORS = {"Unknown": "#6b6f78"}


class GestureDetectionPage(C.Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(5, weight=1)
        self.path: Path | None = None
        self._busy = False
        self._stop = threading.Event()
        C.PageHeader(self, "Gesture Detection (dynamic movements)",
                     "Recognises Waving and Swipe Left / Right / Up / Down from sequences of hand landmarks over time "
                     "(a sliding window of consecutive frames - never a single frame). Windows that are incomplete or "
                     "below the confidence threshold are shown as Unknown.").grid(row=0, column=0, sticky="w")
        self.status_lbl = ttk.Label(self, style="Warn.TLabel", wraplength=900, justify="left")
        self.status_lbl.grid(row=1, column=0, sticky="w", pady=4)
        bar = ttk.Frame(self)
        bar.grid(row=2, column=0, sticky="ew", pady=4)
        ttk.Button(bar, text="Upload video...", style="Accent.TButton", command=self.upload).pack(side="left")
        ttk.Label(bar, text="  Model:").pack(side="left")
        self.model = ttk.Combobox(bar, state="readonly", width=12, values=[])
        self.model.pack(side="left", padx=6)
        self.run_btn = ttk.Button(bar, text="Analyze movement", command=self.run, state="disabled")
        self.run_btn.pack(side="left", padx=6)
        self.stop_btn = ttk.Button(bar, text="Stop", command=self._stop.set, state="disabled")
        self.stop_btn.pack(side="left")
        self.progress = ttk.Progressbar(bar, length=220, maximum=100)
        self.progress.pack(side="left", padx=10)
        add = ttk.Frame(self)
        add.grid(row=3, column=0, sticky="ew", pady=4)
        ttk.Label(add, text="Training data:", style="Muted.TLabel").pack(side="left")
        self.label_var = tk.StringVar(value=config.DYNAMIC_CLASSES[0])
        ttk.Combobox(add, textvariable=self.label_var, width=16, values=config.DYNAMIC_CLASSES).pack(side="left", padx=6)
        ttk.Button(add, text="Add clip(s) to training set...", command=self.add_clips).pack(side="left")
        self.counts = ttk.Label(add, text="", style="Muted.TLabel")
        self.counts.pack(side="left", padx=12)
        self.info = ttk.Label(self, text="No video loaded.", style="Muted.TLabel")
        self.info.grid(row=4, column=0, sticky="w")
        body = ttk.Frame(self)
        body.grid(row=5, column=0, sticky="nsew", pady=6)
        body.columnconfigure(0, weight=2)
        body.columnconfigure(1, weight=3)
        body.rowconfigure(0, weight=1)
        left = ttk.Frame(body)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        left.rowconfigure(1, weight=1)
        left.columnconfigure(0, weight=1)
        self.view = C.ImageView(left, 380, 240, "Video preview")
        self.view.grid(row=0, column=0, sticky="ew")
        self.table = C.DataTable(left, ["Start", "End", "Movement", "Confidence"], [80, 80, 130, 90], height=8)
        self.table.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        self.chart = C.FigureView(body)
        self.chart.grid(row=0, column=1, sticky="nsew")

    def on_show(self) -> None:
        self.on_models_changed()

    def on_models_changed(self) -> None:
        dyn = self.app.get_dynamic()
        if dyn.ready:
            names = dyn.available()
            self.model.config(values=names)
            self.model.set(dyn.meta["best_model"] if dyn.meta["best_model"] in names else (names[0] if names else ""))
            self.status_lbl.config(text="", foreground=C.GOOD)
            self.status_lbl.grid_remove()
        else:
            self.status_lbl.config(text=dyn.error)
            self.status_lbl.grid()
        self.run_btn.config(state="normal" if dyn.ready and self.path else "disabled")
        self._refresh_counts()

    def _refresh_counts(self) -> None:
        parts = []
        if config.SEQUENCES_DIR.exists():
            for d in sorted(config.SEQUENCES_DIR.iterdir()):
                if d.is_dir() and not d.name.startswith("_"):
                    parts.append(f"{d.name}: {sum(1 for f in d.iterdir() if f.suffix.lower() in ma.VIDEO_EXTS)}")
        self.counts.config(text="Clips - " + (", ".join(parts) if parts else "none yet") +
                           f"  (need >= {ma.MIN_CLIPS_PER_CLASS} per gesture, then train with --models lstm cnn1d)")

    def add_clips(self) -> None:
        label = self.label_var.get().strip()
        if not label or any(c in label for c in '\\/:*?"<>|'):
            messagebox.showerror("Invalid name", "Enter a valid gesture name.")
            return
        files = filedialog.askopenfilenames(title=f"Select clips of '{label}'", filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv")])
        added = 0
        for f in files:
            ok, why = validate_video_file(f)
            if not ok:
                messagebox.showwarning("Skipped", f"{Path(f).name}: {why}")
                continue
            dest = config.SEQUENCES_DIR / label
            dest.mkdir(parents=True, exist_ok=True)
            target = dest / Path(f).name
            n = 1
            while target.exists():
                target = dest / f"{Path(f).stem}_{n}{Path(f).suffix}"
                n += 1
            shutil.copyfile(f, target)
            added += 1
        if added:
            self.app.status.set(f"Added {added} clip(s) to '{label}'")
        self._refresh_counts()

    def upload(self) -> None:
        f = filedialog.askopenfilename(title="Select a video", filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv")])
        if not f:
            return
        ok, why = validate_video_file(f)
        if not ok:
            messagebox.showerror("Cannot use this video", why)
            return
        self.path = Path(f)
        cap = cv2.VideoCapture(f)
        okf, frame = cap.read()
        fps, n = cap.get(cv2.CAP_PROP_FPS) or 25, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if okf:
            self.view.show_bgr(frame)
        self.info.config(text=f"{self.path.name} | {fmt_time(n / fps)}")
        self.table.set_rows([])
        self.chart.clear()
        self.run_btn.config(state="normal" if self.app.get_dynamic().ready else "disabled")

    def run(self) -> None:
        dyn = self.app.get_dynamic()
        if not dyn.ready:
            messagebox.showwarning("No dynamic models", dyn.error)
            return
        if self._busy or self.path is None:
            return
        self._busy = True
        self._stop.clear()
        self.run_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.app.status.set("Analysing movement ...")
        threading.Thread(target=self._work, args=(self.path, self.model.get()), daemon=True).start()

    def _work(self, path: Path, model: str) -> None:
        try:
            import time
            from src.hand_detection import HandDetector
            t0 = time.perf_counter()
            with HandDetector(mode="video", max_hands=1, mirrored_input=bool(self.app.settings.get("mirrored_input"))) as det:
                track = ma.extract_track(path, det, stop=self._stop, progress=lambda p: self.app.post(self._prog, p))
            if self._stop.is_set():
                self.app.post(self._finish, None, path, model, 0.0)
                return
            preds = self.app.get_dynamic().predict_track(track, model)
            self.app.post(self._finish, preds, path, model, time.perf_counter() - t0)
        except Exception as e:                                           # noqa: BLE001
            self.app.post(self._fail, e)

    def _prog(self, p: float) -> None:
        self.progress["value"] = p

    def _fail(self, e: Exception) -> None:
        self._busy = False
        self.run_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.app.status.set("Movement analysis failed")
        messagebox.showerror("Movement analysis failed", f"{type(e).__name__}: {e}")

    def _finish(self, preds, path: Path, model: str, dur: float) -> None:
        self._busy = False
        self.run_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.progress["value"] = 100 if preds is not None else 0
        if preds is None:
            self.app.status.set("Stopped")
            return
        if not preds:
            self.info.config(text=f"{path.name}: video too short - at least {ma.SEQ_LEN / ma.TARGET_FPS:.0f} s "
                                  "of footage is needed for one window.")
            self.table.set_rows([])
            return
        segs = ma.segments(preds)
        self.table.set_rows([(fmt_time(s["start_s"]), fmt_time(s["end_s"]), s["label"], f"{s['confidence']:.0%}") for s in segs])
        known = [s for s in segs if s["label"] != "Unknown"]
        for s in known:
            db.add_prediction(path.name, "dynamic", s["label"], s["confidence"], model, dur)
        self.info.config(text=f"{path.name}: {len(known)} movement segment(s) recognised, "
                              f"{len(segs) - len(known)} unknown | {dur:.1f}s | saved to history")
        self._plot(segs)
        self.app.status.set("Movement analysis complete")

    def _plot(self, segs) -> None:
        fig = Figure(figsize=(6, 3.2), dpi=100)
        ax = fig.subplots()
        labels = sorted({s["label"] for s in segs})
        palette = ["#4f9dff", "#3ecf8e", "#e0a030", "#e5534b", "#b072e0", "#5fc3c9"]
        for i, lab in enumerate(labels):
            ax.broken_barh([(s["start_s"], max(s["end_s"] - s["start_s"], 0.05)) for s in segs if s["label"] == lab],
                           (i - .35, .7), color=COLORS.get(lab, palette[i % len(palette)]))
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_xlabel("Time (s)")
        ax.set_title("Detected movements over time", fontsize=10)
        analytics._style(fig, ax, analytics.DARK)
        fig.tight_layout()
        self.chart.draw(fig)
