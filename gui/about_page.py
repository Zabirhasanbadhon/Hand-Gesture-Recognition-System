from __future__ import annotations

import importlib.metadata as md
import platform
from tkinter import ttk

from gui import components as C

PKGS = ["numpy", "pandas", "opencv-contrib-python", "opencv-python", "mediapipe", "scikit-learn", "tensorflow",
        "Pillow", "matplotlib", "seaborn", "reportlab"]


class AboutPage(C.Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        C.PageHeader(self, "About", "AI-Based Hand Gesture Recognition and Classification System").pack(anchor="w")
        txt = ("Gestures are recognised from 21 MediaPipe hand landmarks. Static gestures use classical models and "
               "optional image CNNs trained by training_model.py on the HaGRID dataset (person-disjoint splits). "
               "Dynamic movements (waving, swipes) use LSTM / 1D-CNN models on landmark sequences from your own clips.\n\n"
               "Limitations: accuracy depends on MediaPipe detecting the hand; unusual angles, gloves, motion blur and "
               "very small hands reduce it. Confidence values are probabilities from calibrated or native model outputs "
               "and are measured (log-loss / calibration error) during training, but they are estimates, not guarantees. "
               "Dynamic recognition needs enough clips of your own for each movement.")
        ttk.Label(self, text=txt, wraplength=900, justify="left").pack(anchor="w", pady=12)
        card = C.Card(self, "Environment")
        card.pack(anchor="w", fill="x")
        lines = [f"Python {platform.python_version()} on {platform.system()} {platform.release()}"]
        for p in PKGS:
            try:
                lines.append(f"{p} {md.version(p)}")
            except md.PackageNotFoundError:
                pass
        ttk.Label(card, text="\n".join(lines), style="Card.TLabel", justify="left").pack(anchor="w")
