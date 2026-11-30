from __future__ import annotations

import threading
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from matplotlib.figure import Figure

from database import database as db
from gui import components as C
from src import analytics
from src.preprocessing import read_image_bgr, validate_image_file
from utils import config


class ImageRecognitionPage(C.Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(4, weight=1)
        self.path: Path | None = None
        self.result = None
        self._busy = False
        C.PageHeader(self, "Image Recognition",
                     "Upload a JPG, JPEG, PNG or BMP image. Hands are detected, landmarks drawn and the selected "
                     "trained model classifies each gesture.").grid(row=0, column=0, sticky="w")
        self.notice = C.ModelNotice(self, app)
        self.notice.grid(row=1, column=0, sticky="ew", pady=6)
        bar = ttk.Frame(self)
        bar.grid(row=2, column=0, sticky="ew", pady=6)
        ttk.Button(bar, text="Upload image...", style="Accent.TButton", command=self.upload).pack(side="left")
        ttk.Label(bar, text="  Model:").pack(side="left")
        self.model = ttk.Combobox(bar, state="readonly", width=24, values=app.model_choices())
        self.model.set("Best model (auto)")
        self.model.pack(side="left", padx=6)
        self.run_btn = ttk.Button(bar, text="Run recognition", command=self.run)
        self.run_btn.pack(side="left", padx=6)
        self.save_btn = ttk.Button(bar, text="Save annotated image", command=self.save_annotated, state="disabled")
        self.save_btn.pack(side="left", padx=6)
        self.info = ttk.Label(self, text="No image loaded.", style="Muted.TLabel")
        self.info.grid(row=3, column=0, sticky="w")
        body = ttk.Frame(self)
        body.grid(row=4, column=0, sticky="nsew", pady=8)
        body.columnconfigure((0, 1), weight=1, uniform="v")
        body.rowconfigure(0, weight=3)
        body.rowconfigure(1, weight=2)
        self.orig = C.ImageView(body, 420, 300, "Original image")
        self.orig.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.out = C.ImageView(body, 420, 300, "Annotated output")
        self.out.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        self.table = C.DataTable(body, ["Hand", "Gesture", "Confidence", "Detection score"], [90, 170, 100, 110], height=5,
                                 selectmode="browse")
        self.table.grid(row=1, column=0, sticky="nsew", pady=(10, 0), padx=(0, 6))
        self.table.tree.bind("<<TreeviewSelect>>", lambda e: self._show_probs())
        self.probs = C.FigureView(body)
        self.probs.grid(row=1, column=1, sticky="nsew", pady=(10, 0), padx=(6, 0))

    def on_show(self) -> None:
        self.notice.refresh()
        self.on_models_changed()

    def on_models_changed(self) -> None:
        cur = self.model.get()
        self.model.config(values=self.app.model_choices())
        if cur not in self.model.cget("values"):
            self.model.set("Best model (auto)")

    def upload(self) -> None:
        f = filedialog.askopenfilename(title="Select an image", filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if not f:
            return
        ok, why = validate_image_file(f)
        if not ok:
            messagebox.showerror("Cannot use this image", why)
            return
        self.path = Path(f)
        img = read_image_bgr(f)
        self.orig.show_bgr(img)
        self.out.show_bgr(None)
        self.table.set_rows([])
        self.probs.clear()
        self.save_btn.config(state="disabled")
        self.info.config(text=f"{self.path.name}  ({img.shape[1]}x{img.shape[0]})")
        self.run()

    def run(self) -> None:
        if self._busy:
            return
        if self.path is None:
            messagebox.showinfo("No image", "Upload an image first.")
            return
        if not self.notice.refresh():
            messagebox.showwarning("No trained models", "Training must be completed before prediction.")
            return
        self._busy = True
        self.run_btn.config(state="disabled")
        self.app.status.set("Running recognition ...")
        name, path = self.model.get(), self.path
        threading.Thread(target=self._work, args=(name, path), daemon=True).start()

    def _work(self, name, path) -> None:
        try:
            img = read_image_bgr(path)
            res = self.app.get_predictor().predict_image(img, name)
            self.app.post(self._done, res, path)
        except Exception as e:                                           # noqa: BLE001
            self.app.post(self._fail, e)

    def _fail(self, e: Exception) -> None:
        self._busy = False
        self.run_btn.config(state="normal")
        self.app.status.set("Recognition failed")
        messagebox.showerror("Recognition failed", f"{type(e).__name__}: {e}")

    def _done(self, res, path) -> None:
        self._busy = False
        self.run_btn.config(state="normal")
        self.result = res
        self.out.show_bgr(res.annotated)
        rows = [(p.hand.handedness, p.label, f"{p.confidence:.1%}", f"{p.hand.score:.2f}") for p in res.predictions]
        self.table.set_rows(rows)
        if not res.predictions:
            self.info.config(text=f"{path.name}: no hand could be detected in this image.")
            self.app.status.set("No hand detected")
            self.probs.clear()
            return
        for p in res.predictions:                                        # persist results
            db.add_prediction(path.name, "image", p.label, p.confidence, res.model_name, res.duration_s)
        self.save_btn.config(state="normal")
        self.info.config(text=f"{path.name}: {len(res.predictions)} hand(s) | model {res.model_name} | "
                              f"{res.duration_s * 1000:.0f} ms | result saved to history")
        self.app.status.set("Recognition complete")
        self.table.tree.selection_set(self.table.tree.get_children()[0])
        self._show_probs()

    def _show_probs(self) -> None:
        sel = self.table.tree.selection()
        if not sel or self.result is None:
            return
        p = self.result.predictions[self.table.tree.index(sel[0])]
        fig = Figure(figsize=(5, 2.6), dpi=100)
        ax = fig.subplots()
        top = sorted(p.probabilities.items(), key=lambda kv: kv[1])[-6:]
        ax.barh([k for k, _ in top], [v for _, v in top], color=C.ACCENT)
        ax.set_xlim(0, 1)
        ax.set_title(f"Class probabilities - {p.hand.handedness} hand", fontsize=9)
        analytics._style(fig, ax, analytics.DARK)
        fig.tight_layout()
        self.probs.draw(fig)

    def save_annotated(self) -> None:
        if self.result is None or self.path is None:
            return
        out_dir = config.REPORTS_DIR / "predictions"
        out_dir.mkdir(parents=True, exist_ok=True)
        f = filedialog.asksaveasfilename(initialdir=out_dir, defaultextension=".png",
                                         initialfile=f"{self.path.stem}_annotated.png", filetypes=[("PNG", "*.png")])
        if f:
            ok, buf = cv2.imencode(".png", self.result.annotated)
            if ok:
                Path(f).write_bytes(buf.tobytes())
                self.app.status.set(f"Saved {f}")
