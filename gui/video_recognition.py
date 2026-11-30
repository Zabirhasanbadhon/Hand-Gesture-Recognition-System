from __future__ import annotations

import threading
import time
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import tkinter as tk

import cv2

from database import database as db
from gui import components as C
from src.preprocessing import validate_video_file
from src.video_processing import fmt_time, process_video
from utils import config


class VideoRecognitionPage(C.Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(5, weight=1)
        self.path: Path | None = None
        self._cap = None
        self._playing = False
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._pause = threading.Event()
        self._inflight = 0
        C.PageHeader(self, "Video Recognition",
                     "Upload MP4, AVI, MOV or MKV. Preview the video, then process it frame by frame: hands are "
                     "tracked, each gesture is classified, and transitions, frequencies and timestamps are reported."
                     ).grid(row=0, column=0, sticky="w")
        self.notice = C.ModelNotice(self, app)
        self.notice.grid(row=1, column=0, sticky="ew", pady=6)

        bar = ttk.Frame(self)
        bar.grid(row=2, column=0, sticky="ew", pady=4)
        ttk.Button(bar, text="Upload video...", style="Accent.TButton", command=self.upload).pack(side="left")
        ttk.Label(bar, text="  Model:").pack(side="left")
        self.model = ttk.Combobox(bar, state="readonly", width=22, values=app.model_choices())
        self.model.set("Best model (auto)")
        self.model.pack(side="left", padx=6)
        ttk.Label(bar, text="Process every Nth frame:").pack(side="left", padx=(10, 2))
        self.skip = tk.IntVar(value=int(app.settings.get("video_frame_skip", 2)))
        ttk.Spinbox(bar, from_=1, to=30, width=4, textvariable=self.skip).pack(side="left")
        ttk.Label(bar, text="  Max side (px):").pack(side="left")
        self.side = tk.IntVar(value=int(app.settings.get("video_max_side", 640)))
        ttk.Spinbox(bar, from_=240, to=1920, increment=80, width=6, textvariable=self.side).pack(side="left", padx=4)
        self.export = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Export annotated video", variable=self.export).pack(side="left", padx=10)

        bar2 = ttk.Frame(self)
        bar2.grid(row=3, column=0, sticky="ew", pady=4)
        self.play_btn = ttk.Button(bar2, text="Play preview", command=self.toggle_preview, state="disabled")
        self.play_btn.pack(side="left")
        self.proc_btn = ttk.Button(bar2, text="Process video", style="Accent.TButton", command=self.start, state="disabled")
        self.proc_btn.pack(side="left", padx=8)
        self.pause_btn = ttk.Button(bar2, text="Pause processing", command=self.toggle_pause, state="disabled")
        self.pause_btn.pack(side="left")
        self.stop_btn = ttk.Button(bar2, text="Stop", style="Danger.TButton", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left", padx=8)
        self.progress = ttk.Progressbar(bar2, length=260, maximum=100)
        self.progress.pack(side="left", padx=10)
        self.info = ttk.Label(bar2, text="No video loaded.", style="Muted.TLabel")
        self.info.pack(side="left")

        ttk.Frame(self).grid(row=4, column=0)
        body = ttk.Frame(self)
        body.grid(row=5, column=0, sticky="nsew", pady=6)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)
        self.view = C.ImageView(body, 560, 360, "Video preview / live annotated output")
        self.view.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.tabs = ttk.Notebook(body)
        self.tabs.grid(row=0, column=1, sticky="nsew")
        self.t_time = C.DataTable(self.tabs, ["Time", "Hand", "Gesture", "Confidence"], [80, 70, 130, 90], height=8)
        self.t_trans = C.DataTable(self.tabs, ["Start", "End", "Gesture"], [90, 90, 160], height=8)
        self.t_freq = C.DataTable(self.tabs, ["Gesture", "Frames", "Percent", "Segments"], [140, 70, 80, 80], height=8)
        self.tabs.add(self.t_time, text="Timestamps")
        self.tabs.add(self.t_trans, text="Gesture transitions")
        self.tabs.add(self.t_freq, text="Gesture frequency")

    # ---------------------------------------------------------------- state helpers
    def on_show(self) -> None:
        self.notice.refresh()
        self.on_models_changed()

    def on_models_changed(self) -> None:
        cur = self.model.get()
        self.model.config(values=self.app.model_choices())
        if cur not in self.model.cget("values"):
            self.model.set("Best model (auto)")

    def _running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ---------------------------------------------------------------- preview
    def upload(self) -> None:
        if self._running():
            messagebox.showinfo("Busy", "Stop processing before loading another video.")
            return
        f = filedialog.askopenfilename(title="Select a video", filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv")])
        if not f:
            return
        ok, why = validate_video_file(f)
        if not ok:
            messagebox.showerror("Cannot use this video", why)
            return
        self._close_preview()
        self.path = Path(f)
        self._cap = cv2.VideoCapture(f)
        n, fps = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)), self._cap.get(cv2.CAP_PROP_FPS) or 25
        w, h = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.info.config(text=f"{self.path.name} | {w}x{h} | {fps:.1f} fps | {fmt_time(n / fps)}")
        self._fps = fps
        ok, frame = self._cap.read()
        if ok:
            self.view.show_bgr(frame)
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        for t in (self.t_time, self.t_trans, self.t_freq):
            t.set_rows([])
        self.progress["value"] = 0
        self.play_btn.config(state="normal", text="Play preview")
        self.proc_btn.config(state="normal")

    def _close_preview(self) -> None:
        self._playing = False
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def toggle_preview(self) -> None:
        if self._cap is None or self._running():
            return
        self._playing = not self._playing
        self.play_btn.config(text="Pause preview" if self._playing else "Play preview")
        if self._playing:
            self._tick()

    def _tick(self) -> None:
        if not self._playing or self._cap is None:
            return
        t0 = time.perf_counter()
        ok, frame = self._cap.read()
        if not ok:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._playing = False
            self.play_btn.config(text="Play preview")
            return
        self.view.show_bgr(frame)
        delay = max(1, int(1000 / self._fps - (time.perf_counter() - t0) * 1000))
        self.after(delay, self._tick)

    # ---------------------------------------------------------------- processing
    def start(self) -> None:
        if self.path is None or self._running():
            return
        if not self.notice.refresh():
            messagebox.showwarning("No trained models", "Training must be completed before prediction.")
            return
        self._playing = False
        self.play_btn.config(state="disabled", text="Play preview")
        self._stop.clear()
        self._pause.clear()
        self.proc_btn.config(state="disabled")
        self.pause_btn.config(state="normal", text="Pause processing")
        self.stop_btn.config(state="normal")
        for t in (self.t_time, self.t_trans, self.t_freq):
            t.set_rows([])
        settings = dict(self.app.settings, video_frame_skip=max(1, self.skip.get()), video_max_side=self.side.get())
        export = None
        if self.export.get():
            out = config.REPORTS_DIR / "videos"
            out.mkdir(parents=True, exist_ok=True)
            export = out / f"{self.path.stem}_annotated_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
        self.app.status.set("Processing video ...")
        self._inflight = 0
        self._thread = threading.Thread(target=self._work, args=(self.path, self.model.get(), settings, export), daemon=True)
        self._thread.start()

    def _work(self, path, model, settings, export) -> None:
        try:
            def on_frame(img, info):
                if self._inflight < 2:                    # UI may drop frames; results are never dropped
                    self._inflight += 1
                    self.app.post(self._show_frame, img, info)

            res = process_video(path, self.app.get_predictor(), model, settings, on_frame,
                                lambda p: self.app.post(self._set_progress, p), self._stop, self._pause, export)
            self.app.post(self._done, res, path)
        except Exception as e:                            # noqa: BLE001
            self.app.post(self._fail, e)

    def _show_frame(self, img, info) -> None:
        self._inflight = max(0, self._inflight - 1)
        self.view.show_bgr(img)

    def _set_progress(self, p: float) -> None:
        self.progress["value"] = p

    def _reset_buttons(self) -> None:
        self.proc_btn.config(state="normal")
        self.play_btn.config(state="normal")
        self.pause_btn.config(state="disabled", text="Pause processing")
        self.stop_btn.config(state="disabled")

    def _fail(self, e: Exception) -> None:
        self._reset_buttons()
        self.app.status.set("Video processing failed")
        messagebox.showerror("Video processing failed", f"{type(e).__name__}: {e}")

    def _done(self, res, path: Path) -> None:
        self._reset_buttons()
        self.progress["value"] = 100 if not res.cancelled else self.progress["value"]
        tl = res.timeline
        self.t_time.set_rows([(r.time, r.hand, r.gesture, f"{r.confidence:.1%}") for r in tl.itertuples()])
        self.t_trans.set_rows([(fmt_time(t["start_s"]), fmt_time(t["end_s"]), t["gesture"]) for t in res.transitions])
        self.t_freq.set_rows([(r.gesture, r.frames, f"{r.percent}%", r.segments) for r in res.frequency.itertuples()])
        self.tabs.select(self.t_freq)
        msg = (f"{'Stopped' if res.cancelled else 'Done'}: {res.frames_processed} frames in {res.processing_s:.1f}s | "
               f"dominant: {res.dominant} | mean confidence {res.mean_confidence:.0%}")
        if res.output_path:
            msg += f" | saved {res.output_path.name}"
        self.info.config(text=msg)
        self.app.status.set("Video processing " + ("stopped" if res.cancelled else "complete"))
        if res.frames_processed and len(tl):
            db.add_prediction(path.name, "video", res.dominant, res.mean_confidence, res.model_name, res.processing_s)
        elif not res.cancelled:
            messagebox.showinfo("No hands found", "No hand was detected in the processed frames of this video.")
        if res.output_path:
            if messagebox.askyesno("Annotated video exported", f"Saved to:\n{res.output_path}\n\nOpen the folder?"):
                C.open_path(res.output_path.parent)

    def toggle_pause(self) -> None:
        if self._pause.is_set():
            self._pause.clear()
            self.pause_btn.config(text="Pause processing")
        else:
            self._pause.set()
            self.pause_btn.config(text="Resume processing")

    def stop(self) -> None:
        self._stop.set()
        self._pause.clear()
