from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import messagebox, ttk

import pandas as pd

from gui import components as C
from utils import config

MODELS = [("random_forest", "Random Forest"), ("svm", "SVM"), ("knn", "KNN"), ("decision_tree", "Decision Tree"),
          ("mlp", "MLP"), ("cnn", "CNN (TensorFlow)"), ("mobilenet", "MobileNetV2 (TensorFlow)"),
          ("lstm", "LSTM - dynamic"), ("cnn1d", "1D CNN - dynamic")]
NEEDS_TF = {"cnn", "mobilenet", "lstm", "cnn1d"}


class TrainingPage(C.Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=1)
        self.proc: subprocess.Popen | None = None
        self._stopped = False
        C.PageHeader(self, "Model Training",
                     "Runs training_model.py in a separate process: dataset check/download, MediaPipe landmark "
                     "extraction, training, evaluation and saving. The window stays responsive. Complete training "
                     "before using the prediction pages.").grid(row=0, column=0, sticky="w")

        opts = ttk.Frame(self)
        opts.grid(row=1, column=0, sticky="ew", pady=8)
        for c in range(3):
            opts.columnconfigure(c, weight=1, uniform="o")
        # ---- dataset card
        ds = C.Card(opts, "Dataset")
        ds.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.v_hagrid = tk.BooleanVar(value="hagrid" in app.settings["datasets"])
        self.v_leap = tk.BooleanVar(value="leap" in app.settings["datasets"])
        ttk.Checkbutton(ds, text="HaGRID (primary)", variable=self.v_hagrid, style="Card.TCheckbutton").pack(anchor="w")
        ttk.Checkbutton(ds, text="Leap Gesture Recognition (Kaggle, needs kaggle.json)", variable=self.v_leap,
                        style="Card.TCheckbutton").pack(anchor="w")
        row = ttk.Frame(ds, style="Card.TFrame")
        row.pack(anchor="w", pady=(8, 2))
        ttk.Label(row, text="HaGRID source:", style="Card.TLabel").pack(side="left")
        self.v_source = tk.StringVar(value=app.settings["hagrid_source"])
        ttk.Combobox(row, textvariable=self.v_source, state="readonly", width=12, values=["per_class", "hagrid_512"]).pack(side="left", padx=6)
        row = ttk.Frame(ds, style="Card.TFrame")
        row.pack(anchor="w", pady=2)
        self.v_samples = {}
        for k in ("train", "val", "test"):
            ttk.Label(row, text=f"{k}/class", style="Card.TLabel").pack(side="left", padx=(0, 2))
            self.v_samples[k] = tk.IntVar(value=app.settings["samples_per_class"][k])
            ttk.Spinbox(row, from_=10, to=5000, increment=10, width=5, textvariable=self.v_samples[k]).pack(side="left", padx=(0, 8))
        self.ds_status = ttk.Label(ds, text=self._dataset_status(), style="CardMuted.TLabel", wraplength=330, justify="left")
        self.ds_status.pack(anchor="w", pady=(8, 0))
        # ---- classes card
        cl = C.Card(opts, "Gesture classes (static)")
        cl.grid(row=0, column=1, sticky="nsew", padx=8)
        self.classes = tk.Listbox(cl, selectmode="multiple", exportselection=False, height=8, bg=C.PANEL2, fg=C.FG,
                                  selectbackground=C.ACCENT, relief="flat", highlightthickness=0, activestyle="none")
        for c in config.STATIC_CLASSES:
            self.classes.insert("end", c)
        for i, c in enumerate(config.STATIC_CLASSES):
            if c in app.settings["gesture_classes"]:
                self.classes.selection_set(i)
        self.classes.pack(fill="both", expand=True)
        # ---- models card
        md = C.Card(opts, "Models")
        md.grid(row=0, column=2, sticky="nsew", padx=(8, 0))
        self.v_models = {}
        tf_ok = importlib.util.find_spec("tensorflow") is not None
        for key, label in MODELS:
            var = tk.BooleanVar(value=key in app.settings["models"] and (tf_ok or key not in NEEDS_TF))
            cb = ttk.Checkbutton(md, text=label, variable=var, style="Card.TCheckbutton")
            if key in NEEDS_TF and not tf_ok:
                cb.state(["disabled"])
            cb.pack(anchor="w")
            self.v_models[key] = var
        note = "Dynamic models need clips in dataset/sequences/ (see Gesture Detection page)."
        if not tf_ok:
            note = "TensorFlow is not installed: CNN / MobileNetV2 / LSTM / 1D-CNN are disabled. " + note
        ttk.Label(md, text=note, style="CardMuted.TLabel", wraplength=300, justify="left").pack(anchor="w", pady=(6, 0))

        # ---- run controls + log
        mid = ttk.Frame(self)
        mid.grid(row=2, column=0, sticky="ew")
        self.start_btn = ttk.Button(mid, text="Start training", style="Accent.TButton", command=self.start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(mid, text="Stop", style="Danger.TButton", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left", padx=8)
        self.progress = ttk.Progressbar(mid, length=340, maximum=100)
        self.progress.pack(side="left", padx=10)
        self.status = ttk.Label(mid, text="Idle", style="Muted.TLabel")
        self.status.pack(side="left")
        self.task = ttk.Label(self, text="", style="Muted.TLabel")
        self.task.grid(row=4, column=0, sticky="w")
        pan = ttk.Panedwindow(self, orient="vertical")
        pan.grid(row=3, column=0, sticky="nsew", pady=8)
        self.log = C.LogBox(pan, height=10)
        pan.add(self.log, weight=3)
        res = ttk.Frame(pan)
        pan.add(res, weight=2)
        ttk.Label(res, text="Evaluation results (latest training run)", style="Muted.TLabel").pack(anchor="w")
        self.table = C.DataTable(res, ["Model", "Val acc", "Val F1", "Test acc", "Train time (s)", "Best"],
                                 [200, 90, 90, 90, 120, 60], height=5)
        self.table.pack(fill="both", expand=True)
        self._load_results()

    # ----------------------------------------------------------------------------
    def _dataset_status(self) -> str:
        meta = config.PROCESSED_DIR / "manifest_meta.json"
        if meta.exists():
            try:
                m = json.loads(meta.read_text(encoding="utf-8"))
                return f"Dataset prepared locally: {m['n_images']} images, {len(m['classes'])} classes ({m['created']}). It will not be downloaded again."
            except (OSError, json.JSONDecodeError, KeyError):
                pass
        return "Dataset not downloaded yet - it will be downloaded automatically (selected images only)."

    def _load_results(self) -> None:
        f = config.TRAINING_REPORT_DIR / "model_comparison.csv"
        if not f.exists():
            self.table.set_rows([])
            return
        df = pd.read_csv(f)
        self.table.set_rows([(r.model, f"{r.val_accuracy:.3f}", f"{r.val_f1_macro:.3f}", f"{r.test_accuracy:.3f}",
                              f"{r.train_time_s:.1f}", "BEST" if r.is_best else "") for r in df.itertuples()],
                            ["best" if b else "" for b in df["is_best"]])

    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    # ----------------------------------------------------------------------------
    def start(self) -> None:
        if self.is_running():
            return
        datasets = [n for n, v in (("hagrid", self.v_hagrid), ("leap", self.v_leap)) if v.get()]
        models = [k for k, v in self.v_models.items() if v.get()]
        classes = [self.classes.get(i) for i in self.classes.curselection()]
        static = [m for m in models if m not in ("lstm", "cnn1d")]
        if static and (not datasets or len(classes) < 2):
            messagebox.showerror("Selection incomplete", "Choose at least one dataset and two gesture classes.")
            return
        if not models:
            messagebox.showerror("Selection incomplete", "Choose at least one model.")
            return
        args = [sys.executable, "-u", str(config.ROOT / "training_model.py"), "--models", *models]
        if static:
            args += ["--datasets", *datasets, "--hagrid-source", self.v_source.get(), "--classes", ",".join(classes),
                     "--samples-train", str(self.v_samples["train"].get()), "--samples-val", str(self.v_samples["val"].get()),
                     "--samples-test", str(self.v_samples["test"].get())]
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self.proc = subprocess.Popen(args, cwd=str(config.ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         env=env, creationflags=flags)
        except OSError as e:
            messagebox.showerror("Cannot start training", str(e))
            return
        self._stopped = False
        self.log.clear()
        self.log.append("$ " + " ".join(a if " " not in a else f'"{a}"' for a in args[1:]))
        self.progress["value"] = 0
        self.status.config(text="Starting ...")
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.app.status.set("Training in progress ...")
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()

    def _reader(self, proc: subprocess.Popen) -> None:
        buf = b""
        while True:
            chunk = proc.stdout.read1(2048) if hasattr(proc.stdout, "read1") else proc.stdout.read(2048)
            if not chunk:
                break
            buf += chunk
            parts = re.split(rb"[\r\n]+", buf)
            buf = parts.pop()
            for p in parts:
                if p.strip():
                    self.app.post(self._on_line, p.decode("utf-8", "replace"))
        if buf.strip():
            self.app.post(self._on_line, buf.decode("utf-8", "replace"))
        self.app.post(self._on_exit, proc.wait())

    def _on_line(self, line: str) -> None:
        if line.startswith("PROGRESS|"):
            _, pct, msg = (line.split("|", 2) + [""])[:3]
            try:
                self.progress["value"] = float(pct)
            except ValueError:
                pass
            self.status.config(text=msg)
        elif "%|" in line or "it/s" in line or "s/it" in line:        # tqdm bar -> single status line
            self.task.config(text=line.strip()[-120:])
        else:
            self.log.append(line)
            if "Dataset ready" in line or "already prepared" in line:
                self.ds_status.config(text=self._dataset_status())

    def _on_exit(self, rc: int) -> None:
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.task.config(text="")
        self.ds_status.config(text=self._dataset_status())
        if self._stopped:
            self.status.config(text="Stopped")
            self.app.status.set("Training stopped")
            return
        self._load_results()
        if rc == 0:
            self.progress["value"] = 100
            self.status.config(text="Training complete")
            self.app.status.set("Training complete")
            self.app.reload_models()
            messagebox.showinfo("Training complete", "Training finished successfully.\nThe new models are loaded and ready to use.")
        else:
            msgs = {3: "The dataset could not be downloaded - see the log for the official link.",
                    4: "Dynamic-gesture training was skipped (not enough clips)."}
            self.status.config(text=f"Finished with errors (code {rc})")
            self.app.status.set("Training failed")
            self.app.reload_models()
            messagebox.showwarning("Training did not complete", msgs.get(rc, "See the log for details.") +
                                   f"\nFull log: {config.LOGS_DIR / 'training_log.txt'}")

    def stop(self) -> None:
        if self.is_running():
            self._stopped = True
            self.proc.terminate()
            self.log.append("-- training stopped by user (models from earlier runs are untouched) --")

    def on_show(self) -> None:
        self.ds_status.config(text=self._dataset_status())
        self._load_results()
