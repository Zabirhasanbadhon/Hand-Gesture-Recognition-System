"""Theme and reusable Tkinter components (dark-gray / white with a blue accent)."""
from __future__ import annotations

import os
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import cv2
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image, ImageTk

BG, PANEL, PANEL2 = "#1e1f22", "#2b2d31", "#383a40"
FG, MUTED = "#f2f3f5", "#a0a4ab"
ACCENT, GOOD, WARN, BAD = "#4f9dff", "#3ecf8e", "#e0a030", "#e5534b"
FONT = ("Segoe UI", 10)


def configure_style(root: tk.Misc) -> None:
    root.configure(bg=BG)
    root.option_add("*Font", FONT)
    root.option_add("*TCombobox*Listbox.background", PANEL2)
    root.option_add("*TCombobox*Listbox.foreground", FG)
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
    s = ttk.Style(root)
    s.theme_use("clam")
    s.configure(".", background=BG, foreground=FG, fieldbackground=PANEL2, bordercolor=PANEL2, lightcolor=PANEL2,
                darkcolor=PANEL2, troughcolor=PANEL, focuscolor=ACCENT, font=FONT)
    s.configure("TFrame", background=BG)
    s.configure("Card.TFrame", background=PANEL)
    s.configure("TLabel", background=BG, foreground=FG)
    s.configure("Card.TLabel", background=PANEL, foreground=FG)
    s.configure("Muted.TLabel", background=BG, foreground=MUTED)
    s.configure("CardMuted.TLabel", background=PANEL, foreground=MUTED)
    s.configure("Title.TLabel", background=BG, foreground=FG, font=("Segoe UI Semibold", 18))
    s.configure("Value.TLabel", background=PANEL, foreground=FG, font=("Segoe UI Semibold", 20))
    s.configure("Warn.TLabel", background=BG, foreground=WARN)
    s.configure("TButton", background=PANEL2, foreground=FG, padding=(12, 6), borderwidth=0)
    s.map("TButton", background=[("active", "#4a4d55"), ("disabled", PANEL)], foreground=[("disabled", MUTED)])
    s.configure("Accent.TButton", background=ACCENT, foreground="white", padding=(14, 7))
    s.map("Accent.TButton", background=[("active", "#6aaeff"), ("disabled", PANEL)])
    s.configure("Danger.TButton", background=BAD, foreground="white")
    s.configure("Side.TButton", background=PANEL, foreground=FG, anchor="w", padding=(18, 10), borderwidth=0)
    s.map("Side.TButton", background=[("active", PANEL2)])
    s.configure("SideActive.TButton", background=ACCENT, foreground="white", anchor="w", padding=(18, 10))
    s.configure("TCheckbutton", background=BG, foreground=FG)
    s.configure("Card.TCheckbutton", background=PANEL, foreground=FG)
    s.map("TCheckbutton", background=[("active", BG)])
    s.configure("TEntry", fieldbackground=PANEL2, foreground=FG, insertcolor=FG)
    s.configure("TCombobox", fieldbackground=PANEL2, foreground=FG, arrowcolor=FG)
    s.map("TCombobox", fieldbackground=[("readonly", PANEL2)], foreground=[("readonly", FG)])
    s.configure("TSpinbox", fieldbackground=PANEL2, foreground=FG, arrowcolor=FG)
    s.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=PANEL, borderwidth=0, thickness=14)
    s.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=FG, rowheight=26, borderwidth=0)
    s.configure("Treeview.Heading", background=PANEL2, foreground=FG, relief="flat", padding=6)
    s.map("Treeview", background=[("selected", ACCENT)], foreground=[("selected", "white")])
    s.configure("TNotebook", background=BG, borderwidth=0)
    s.configure("TNotebook.Tab", background=PANEL, foreground=MUTED, padding=(14, 7))
    s.map("TNotebook.Tab", background=[("selected", PANEL2)], foreground=[("selected", FG)])
    s.configure("TScale", background=BG, troughcolor=PANEL2)


def open_path(path: str | Path) -> None:
    path = str(path)
    if hasattr(os, "startfile"):
        os.startfile(path)                                   # Windows
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", path])


class Page(ttk.Frame):
    """Base class: ``on_show`` runs every time the page becomes visible."""

    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app

    def on_show(self) -> None: ...

    def on_models_changed(self) -> None: ...


class PageHeader(ttk.Frame):
    def __init__(self, parent, title: str, subtitle: str = ""):
        super().__init__(parent)
        ttk.Label(self, text=title, style="Title.TLabel").pack(anchor="w")
        if subtitle:
            ttk.Label(self, text=subtitle, style="Muted.TLabel", wraplength=900, justify="left").pack(anchor="w", pady=(2, 0))


class Card(ttk.Frame):
    def __init__(self, parent, title: str = "", **kw):
        super().__init__(parent, style="Card.TFrame", padding=12, **kw)
        if title:
            ttk.Label(self, text=title, style="CardMuted.TLabel").pack(anchor="w", pady=(0, 6))


class StatCard(Card):
    def __init__(self, parent, title: str):
        super().__init__(parent, title)
        self.value = ttk.Label(self, text="-", style="Value.TLabel")
        self.value.pack(anchor="w")
        self.sub = ttk.Label(self, text="", style="CardMuted.TLabel")
        self.sub.pack(anchor="w")

    def set(self, value, sub: str = "") -> None:
        self.value.config(text=str(value))
        self.sub.config(text=sub)


class LogBox(ttk.Frame):
    def __init__(self, parent, height: int = 12):
        super().__init__(parent)
        self.text = tk.Text(self, height=height, bg="#17181a", fg="#d7d9dc", insertbackground=FG, relief="flat",
                            font=("Consolas", 9), wrap="word", state="disabled", padx=8, pady=6)
        sb = ttk.Scrollbar(self, command=self.text.yview)
        self.text.config(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.text.pack(side="left", fill="both", expand=True)

    def append(self, line: str) -> None:
        self.text.config(state="normal")
        self.text.insert("end", line + "\n")
        if int(self.text.index("end-1c").split(".")[0]) > 2500:
            self.text.delete("1.0", "500.0")
        self.text.see("end")
        self.text.config(state="disabled")

    def clear(self) -> None:
        self.text.config(state="normal")
        self.text.delete("1.0", "end")
        self.text.config(state="disabled")


class ImageView(tk.Frame):
    """Shows a BGR numpy image scaled to fit, keeping aspect ratio."""

    def __init__(self, parent, width: int = 420, height: int = 320, placeholder: str = "No image"):
        super().__init__(parent, bg="#17181a", width=width, height=height)
        self.pack_propagate(False)
        self.label = tk.Label(self, bg="#17181a", fg=MUTED, text=placeholder)
        self.label.pack(fill="both", expand=True)
        self._photo = None
        self._placeholder = placeholder

    def show_bgr(self, img: np.ndarray | None) -> None:
        if img is None:
            self._photo = None
            self.label.config(image="", text=self._placeholder)
            return
        w, h = max(self.winfo_width(), 50), max(self.winfo_height(), 50)
        ih, iw = img.shape[:2]
        s = min(w / iw, h / ih)
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).resize(
            (max(1, int(iw * s)), max(1, int(ih * s))), Image.LANCZOS)
        self._photo = ImageTk.PhotoImage(pil)
        self.label.config(image=self._photo, text="")


class FigureView(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self._canvas = None

    def draw(self, fig) -> None:
        if self._canvas is not None:
            self._canvas.get_tk_widget().destroy()
        self._canvas = FigureCanvasTkAgg(fig, master=self)
        self._canvas.draw()
        self._canvas.get_tk_widget().pack(fill="both", expand=True)

    def clear(self) -> None:
        if self._canvas is not None:
            self._canvas.get_tk_widget().destroy()
            self._canvas = None


class DataTable(ttk.Frame):
    def __init__(self, parent, columns: list[str], widths: list[int] | None = None, height: int = 10,
                 on_sort=None, selectmode: str = "extended"):
        super().__init__(parent)
        self.columns, self.on_sort = columns, on_sort
        self.tree = ttk.Treeview(self, columns=columns, show="headings", height=height, selectmode=selectmode)
        for i, c in enumerate(columns):
            self.tree.heading(c, text=c, command=(lambda c=c: self.on_sort(c)) if on_sort else "")
            self.tree.column(c, width=(widths[i] if widths else 110), anchor="w")
        vs = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vs.set)
        self.tree.tag_configure("best", foreground=GOOD)
        vs.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="both", expand=True)

    def set_rows(self, rows: list[tuple], tags: list[str] | None = None) -> None:
        self.tree.delete(*self.tree.get_children())
        for i, r in enumerate(rows):
            self.tree.insert("", "end", values=r, tags=(tags[i],) if tags and tags[i] else ())

    def selected_values(self) -> list[tuple]:
        return [self.tree.item(i, "values") for i in self.tree.selection()]


class ModelNotice(ttk.Frame):
    """Banner shown while no trained models exist."""

    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        self.label = ttk.Label(self, style="Warn.TLabel", wraplength=760, justify="left")
        self.label.pack(side="left", padx=(0, 12))
        ttk.Button(self, text="Open Model Training", command=lambda: app.show_page("training")).pack(side="left")

    def refresh(self) -> bool:
        """Place the notice with grid() once (row of your choice); this shows/hides it."""
        pred = self.app.get_predictor()
        if pred.ready:
            self.grid_remove()
            return True
        self.label.config(text="Training must be completed before prediction. " + str(pred.error))
        self.grid()
        return False
