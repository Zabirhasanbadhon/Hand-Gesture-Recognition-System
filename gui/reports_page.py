from __future__ import annotations

import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from gui import components as C
from src import report_generator as rg
from utils import config


class ReportsPage(C.Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=1)
        C.PageHeader(self, "Reports", "Export prediction history and model comparison as CSV, or a complete PDF report with "
                     "model details, dataset info, evaluation metrics, prediction statistics and charts.").grid(row=0, column=0, sticky="w")
        bar = ttk.Frame(self)
        bar.grid(row=1, column=0, sticky="ew", pady=10)
        ttk.Button(bar, text="Export predictions (CSV)", command=lambda: self._save("predictions", ".csv")).pack(side="left")
        ttk.Button(bar, text="Export model comparison (CSV)", command=lambda: self._save("models", ".csv")).pack(side="left", padx=8)
        self.pdf_btn = ttk.Button(bar, text="Generate PDF report", style="Accent.TButton", command=lambda: self._save("pdf", ".pdf"))
        self.pdf_btn.pack(side="left")
        ttk.Button(bar, text="Open reports folder", command=lambda: C.open_path(config.REPORTS_DIR)).pack(side="right")
        self.msg = ttk.Label(self, text="", style="Muted.TLabel")
        self.msg.grid(row=2, column=0, sticky="w")
        self.files = tk.Listbox(self, bg=C.PANEL, fg=C.FG, selectbackground=C.ACCENT, relief="flat", highlightthickness=0)
        self.files.grid(row=3, column=0, sticky="nsew", pady=8)
        self.files.bind("<Double-Button-1>", self._open)
        self._paths = []

    def on_show(self) -> None:
        config.REPORTS_DIR.mkdir(exist_ok=True)
        self._paths = sorted((p for p in config.REPORTS_DIR.iterdir() if p.suffix.lower() in (".csv", ".pdf", ".png", ".mp4")),
                             key=lambda p: p.stat().st_mtime, reverse=True)
        self.files.delete(0, "end")
        for p in self._paths:
            self.files.insert("end", f"{p.name}    ({time.strftime('%Y-%m-%d %H:%M', time.localtime(p.stat().st_mtime))})")

    def _open(self, _e=None) -> None:
        sel = self.files.curselection()
        if sel:
            C.open_path(self._paths[sel[0]])

    def _save(self, kind: str, ext: str) -> None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        name = {"predictions": "predictions", "models": "model_comparison", "pdf": "gesture_report"}[kind] + f"_{stamp}{ext}"
        f = filedialog.asksaveasfilename(initialdir=config.REPORTS_DIR, initialfile=name, defaultextension=ext,
                                         filetypes=[(ext.upper().strip("."), f"*{ext}")])
        if not f:
            return
        self.msg.config(text="Working ...")
        self.pdf_btn.config(state="disabled")
        threading.Thread(target=self._work, args=(kind, f), daemon=True).start()

    def _work(self, kind: str, f: str) -> None:
        try:
            {"predictions": rg.export_predictions_csv, "models": rg.export_model_comparison_csv, "pdf": rg.build_pdf_report}[kind](f)
            self.app.post(self._ok, f)
        except Exception as e:                                           # noqa: BLE001
            self.app.post(self._err, e)

    def _ok(self, f: str) -> None:
        self.pdf_btn.config(state="normal")
        self.msg.config(text=f"Saved {f}")
        self.on_show()
        if messagebox.askyesno("Report saved", f"{f}\n\nOpen it now?"):
            C.open_path(f)

    def _err(self, e: Exception) -> None:
        self.pdf_btn.config(state="normal")
        self.msg.config(text="")
        messagebox.showerror("Export failed", f"{type(e).__name__}: {e}")
