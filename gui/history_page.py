from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from database import database as db
from gui import components as C
from src import report_generator
from utils import config


class HistoryPage(C.Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)
        self.sort_col, self.desc = "prediction_id", True
        C.PageHeader(self, "Prediction History", "Every recognition result is stored in the local SQLite database. "
                     "Search, filter, sort (click a column heading), delete or export records.").grid(row=0, column=0, sticky="w")
        bar = ttk.Frame(self)
        bar.grid(row=1, column=0, sticky="ew", pady=8)
        ttk.Label(bar, text="Search:").pack(side="left")
        self.q = tk.StringVar()
        e = ttk.Entry(bar, textvariable=self.q, width=24)
        e.pack(side="left", padx=6)
        e.bind("<Return>", lambda ev: self.refresh())
        self.f_type = self._combo(bar, "Type", [""])
        self.f_gesture = self._combo(bar, "Gesture", [""])
        self.f_model = self._combo(bar, "Model", [""])
        ttk.Button(bar, text="Apply", command=self.refresh).pack(side="left", padx=4)
        ttk.Button(bar, text="Reset", command=self.reset).pack(side="left")
        ttk.Button(bar, text="Export CSV...", command=self.export).pack(side="right")
        ttk.Button(bar, text="Delete selected", style="Danger.TButton", command=self.delete).pack(side="right", padx=8)
        self.table = C.DataTable(self, list(db.COLUMNS), [60, 220, 80, 150, 90, 150, 160, 100], height=18, on_sort=self.sort_by)
        self.table.grid(row=2, column=0, sticky="nsew")
        self.count = ttk.Label(self, text="", style="Muted.TLabel")
        self.count.grid(row=3, column=0, sticky="w", pady=4)

    def _combo(self, bar, label, values):
        ttk.Label(bar, text=f"  {label}:").pack(side="left")
        c = ttk.Combobox(bar, state="readonly", width=14, values=values)
        c.set("")
        c.pack(side="left", padx=4)
        c.bind("<<ComboboxSelected>>", lambda e: self.refresh())
        return c

    def on_show(self) -> None:
        self.f_type.config(values=[""] + db.distinct_values("input_type"))
        self.f_gesture.config(values=[""] + db.distinct_values("predicted_gesture"))
        self.f_model.config(values=[""] + db.distinct_values("model_name"))
        self.refresh()

    def reset(self) -> None:
        self.q.set("")
        for c in (self.f_type, self.f_gesture, self.f_model):
            c.set("")
        self.refresh()

    def sort_by(self, heading: str) -> None:
        col = db.COLUMNS[heading]
        self.desc = not self.desc if col == self.sort_col else False
        self.sort_col = col
        self.refresh()

    def _df(self):
        return db.query_predictions(self.q.get().strip(), self.f_type.get(), self.f_gesture.get(), self.f_model.get(),
                                    self.sort_col, self.desc)

    def refresh(self) -> None:
        df = self._df()
        rows = [(r.prediction_id, r.input_filename, r.input_type, r.predicted_gesture,
                 "" if r.confidence is None or r.confidence != r.confidence else f"{r.confidence:.1%}", r.model_name,
                 r.timestamp, "" if r.processing_duration is None or r.processing_duration != r.processing_duration
                 else f"{r.processing_duration:.2f}") for r in df.itertuples()]
        self.table.set_rows(rows)
        self.count.config(text=f"{len(rows)} record(s)")

    def delete(self) -> None:
        sel = self.table.selected_values()
        if not sel:
            messagebox.showinfo("Nothing selected", "Select one or more records first.")
            return
        if messagebox.askyesno("Delete records", f"Permanently delete {len(sel)} selected record(s)?"):
            db.delete_predictions([int(v[0]) for v in sel])
            self.on_show()

    def export(self) -> None:
        config.REPORTS_DIR.mkdir(exist_ok=True)
        f = filedialog.asksaveasfilename(initialdir=config.REPORTS_DIR, defaultextension=".csv", initialfile="prediction_history.csv",
                                         filetypes=[("CSV", "*.csv")])
        if f:
            report_generator.export_predictions_csv(f, self._df())
            self.app.status.set(f"Exported {f}")
