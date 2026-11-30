"""Dataset manager: availability check, selective download, validation, manifest.

Output of ``prepare_datasets`` is a manifest (DataFrame, also saved to
dataset/processed/manifest.csv) with one row per usable image:

    path (relative to project root), dataset, source_class, label, split, group

``split`` comes from the *subject* level (HaGRID user_id / Leap subject folder), and
``group`` identifies the subject, so no person appears in more than one split.
"""
from __future__ import annotations

import json
import random
import re
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.dataset_downloader import (DatasetDownloadError, RemoteZip, download_kaggle_dataset,
                                    extract_zip, ZipEntry)
from src.preprocessing import IMAGE_EXTS, decode_image_bytes, read_image_bgr
from utils import config
from utils.helpers import atomic_write_text, now_iso, stable_hash

MANIFEST_CSV = config.PROCESSED_DIR / "manifest.csv"
MANIFEST_META = config.PROCESSED_DIR / "manifest_meta.json"
Log = Callable[[str], None]


# ==========================================================================
# HaGRID
# ==========================================================================
def _hagrid_meta(classes: list[str], log: Log) -> dict[str, dict[str, list]]:
    """{hagrid_class: {image_stem: [split, user_id]}}, cached in dataset/raw/hagrid_meta.json.

    Only images that contain exactly one labelled hand of the wanted class are kept
    (clean single-gesture samples). Annotation files are read selectively from the
    official annotations archive (no full download).
    """
    cache = config.RAW_DIR / "hagrid_meta.json"
    meta = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    missing = [c for c in classes if c not in meta]
    if not missing:
        return meta
    log(f"Reading official HaGRID annotations for {len(missing)} class(es) ({', '.join(missing)}) ...")
    rz = RemoteZip(config.HAGRID_ANNOTATIONS_URL, link=config.HAGRID_REPO)
    pat = re.compile(r"(?:^|/)(train|val|test)/([^/]+)\.json$")
    wanted: dict[str, list[tuple[str, ZipEntry]]] = {c: [] for c in missing}

    def keep(name: str) -> bool:
        m = pat.search(name)
        return bool(m and m.group(2) in wanted)

    for e in rz.list_entries(keep, desc="Annotation index"):
        m = pat.search(e.name)
        wanted[m.group(2)].append((m.group(1), e))
    for cls in missing:
        if len(wanted[cls]) < 2:
            raise DatasetDownloadError(f"No annotations found for HaGRID class '{cls}'.", config.HAGRID_REPO)
        entries: dict[str, list] = {}
        for split, e in wanted[cls]:
            data = json.loads(rz.read(e))
            for stem, ann in data.items():
                labels = ann.get("labels") or []
                if len(labels) == 1 and labels[0] == cls:
                    entries[stem] = [split, ann.get("user_id", stem)]
        meta[cls] = entries
        log(f"  {cls}: {len(entries)} single-hand annotated images")
        atomic_write_text(cache, json.dumps(meta))
    return meta


def _hagrid_index(classes: list[str], source: str, log: Log) -> dict[str, list[ZipEntry]]:
    """Image index per class (zip entries), cached in dataset/raw/hagrid_index_<source>_<class>.json."""
    out: dict[str, list[ZipEntry]] = {}
    todo = []
    for cls in classes:
        f = config.RAW_DIR / f"hagrid_index_{source}_{cls}.json"
        if f.exists():
            out[cls] = [ZipEntry.from_list(v) for v in json.loads(f.read_text(encoding="utf-8"))]
        else:
            todo.append(cls)
    if source == "hagrid_512" and todo:
        log("Indexing the 512px HaGRID archive (about 1M entries; needs ~100 MB of index data) ...")
        rz = RemoteZip(config.HAGRID_512_URL, link=config.HAGRID_REPO)
        want = set(todo)
        found: dict[str, list[ZipEntry]] = {c: [] for c in todo}
        for e in rz.list_entries(lambda n: Path(n).suffix.lower() in IMAGE_EXTS and n.split("/")[-2] in want,
                                 desc="HaGRID-512 index"):
            found[e.name.split("/")[-2]].append(e)
        for cls, ents in found.items():
            out[cls] = ents
            atomic_write_text(config.RAW_DIR / f"hagrid_index_{source}_{cls}.json",
                              json.dumps([e.to_list() for e in ents]))
    else:
        for cls in todo:
            log(f"Indexing remote archive for '{cls}' ...")
            rz = RemoteZip(config.hagrid_class_zip_url(cls), link=config.HAGRID_REPO)
            ents = rz.list_entries(lambda n: Path(n).suffix.lower() in IMAGE_EXTS, desc=f"{cls} index")
            out[cls] = ents
            atomic_write_text(config.RAW_DIR / f"hagrid_index_{source}_{cls}.json",
                              json.dumps([e.to_list() for e in ents]))
    for cls in classes:
        if not out.get(cls):
            raise DatasetDownloadError(f"No images found in the archive for class '{cls}'.", config.HAGRID_REPO)
    return out


def _select_samples(entries: list[ZipEntry], meta_cls: dict[str, list], counts: dict[str, int],
                    per_user_cap: int, seed: int) -> list[tuple[ZipEntry, str, str]]:
    """Deterministic subject-aware sampling: <= per_user_cap images per user, official splits."""
    rng = random.Random(seed)
    by_split: dict[str, list[tuple[ZipEntry, str]]] = {"train": [], "val": [], "test": []}
    for e in entries:
        stem = Path(e.name).stem
        info = meta_cls.get(stem)
        if info and info[0] in by_split:
            by_split[info[0]].append((e, info[1]))
    chosen = []
    for split, items in by_split.items():
        items.sort(key=lambda t: t[0].name)
        rng.shuffle(items)
        used: dict[str, int] = {}
        n = 0
        for e, user in items:
            if n >= counts[split]:
                break
            if used.get(user, 0) >= per_user_cap:
                continue
            used[user] = used.get(user, 0) + 1
            chosen.append((e, split, user))
            n += 1
    return chosen


def _prepare_hagrid(settings: dict, log: Log, progress: Callable[[float, str], None]) -> list[dict]:
    inv = {v: k for k, v in config.HAGRID_TO_GESTURE.items()}
    classes = [c for c in settings["gesture_classes"] if c in inv]
    skipped = [c for c in settings["gesture_classes"] if c not in inv]
    if skipped:
        log(f"HaGRID has no mapping for: {', '.join(skipped)} (skipped for this dataset)")
    hagrid_classes = [inv[c] for c in classes]
    meta = _hagrid_meta(hagrid_classes, log)
    index = _hagrid_index(hagrid_classes, settings["hagrid_source"], log)

    jobs, rows = [], []
    out_root = config.EXTRACTED_DIR / "hagrid"
    for g_cls, label in zip(hagrid_classes, classes):
        chosen = _select_samples(index[g_cls], meta[g_cls], settings["samples_per_class"],
                                 settings["max_images_per_user_per_class"], settings["random_state"])
        if not chosen:
            raise DatasetDownloadError(f"No usable HaGRID samples for '{g_cls}'.", config.HAGRID_REPO)
        for e, split, user in chosen:
            dest = out_root / g_cls / f"{Path(e.name).stem}{Path(e.name).suffix.lower()}"
            jobs.append((g_cls, e, dest))
            rows.append({"path": dest.relative_to(config.ROOT).as_posix(), "dataset": "hagrid",
                         "source_class": g_cls, "label": label, "split": split, "group": f"hagrid:{user}"})

    todo = [j for j in jobs if not (j[2].exists() and j[2].stat().st_size > 0)]
    log(f"HaGRID: {len(jobs)} images selected, {len(jobs) - len(todo)} already on disk, {len(todo)} to download")
    if todo:
        zips: dict[str, RemoteZip] = {}
        if settings["hagrid_source"] == "hagrid_512":
            shared = RemoteZip(config.HAGRID_512_URL, link=config.HAGRID_REPO)
            zips = {j[0]: shared for j in todo}
        else:
            for g_cls in {j[0] for j in todo}:
                zips[g_cls] = RemoteZip(config.hagrid_class_zip_url(g_cls), link=config.HAGRID_REPO)

        def fetch(job):
            g_cls, e, dest = job
            data = zips[g_cls].read(e)
            if decode_image_bytes(data) is None:
                raise IOError(f"{e.name}: downloaded data is not a decodable image")
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)

        failures = []
        with ThreadPoolExecutor(max_workers=settings["download_workers"]) as ex:
            futs = {ex.submit(fetch, j): j for j in todo}
            bar = tqdm(total=len(futs), desc="Downloading HaGRID images", unit="img")
            for i, fut in enumerate(as_completed(futs)):
                try:
                    fut.result()
                except Exception as exc:                       # noqa: BLE001
                    failures.append((futs[fut][2].name, str(exc)))
                bar.update(1)
                if i % 25 == 0:
                    progress(5 + 25 * (i + 1) / len(futs), f"Downloading images {i + 1}/{len(futs)}")
            bar.close()
        if failures:
            log(f"WARNING: {len(failures)} image(s) failed to download (first: {failures[0]}). They will be skipped.")
    return rows


# ==========================================================================
# Leap Gesture Recognition (Kaggle)
# ==========================================================================
def _prepare_leap(settings: dict, log: Log) -> list[dict]:
    root = config.EXTRACTED_DIR / "leap"
    if not any(root.rglob("*.png")):
        log("Leap dataset not found locally - downloading via Kaggle API ...")
        zip_path = download_kaggle_dataset(config.KAGGLE_LEAP_SLUG, config.RAW_DIR / "leap", config.KAGGLE_LEAP_URL)
        extract_zip(zip_path, root, desc="Extracting Leap dataset")
    wanted = {k: v for k, v in config.LEAP_TO_GESTURE.items() if v in settings["gesture_classes"]}
    if not wanted:
        log("Leap: none of the selected classes exist in this dataset - skipped")
        return []
    class_dirs: dict[str, list[tuple[Path, str]]] = {}
    for d in root.rglob("*"):
        if d.is_dir() and d.name in wanted and d.parent.name.isdigit():
            class_dirs.setdefault(d.name, []).append((d, d.parent.name))
    subjects = sorted({s for lst in class_dirs.values() for _, s in lst})
    if len(subjects) < 5:
        raise DatasetDownloadError(f"Unexpected Leap folder structure under {root}", config.KAGGLE_LEAP_URL)
    rng = random.Random(settings["random_state"])
    perm = subjects[:]
    rng.shuffle(perm)
    n_val = n_test = max(1, round(len(subjects) * 0.2))
    split_of = {s: "test" for s in perm[:n_test]}
    split_of.update({s: "val" for s in perm[n_test:n_test + n_val]})
    rows = []
    for g_cls, lst in class_dirs.items():
        by_split: dict[str, list[tuple[Path, str]]] = {"train": [], "val": [], "test": []}
        for d, subj in lst:
            for f in sorted(d.glob("*.png")):
                by_split[split_of.get(subj, "train")].append((f, subj))
        for split, items in by_split.items():
            rng.shuffle(items)
            for f, subj in items[:settings["samples_per_class"][split]]:
                rows.append({"path": f.relative_to(config.ROOT).as_posix(), "dataset": "leap",
                             "source_class": g_cls, "label": wanted[g_cls], "split": split,
                             "group": f"leap:{subj}"})
    log(f"Leap: {len(rows)} images selected from {len(subjects)} subjects")
    return rows


# ==========================================================================
# Validation + orchestration
# ==========================================================================
def validate_images(manifest: pd.DataFrame, log: Log) -> pd.DataFrame:
    """Check every image decodes. Corrupted downloaded files are deleted; all are reported."""
    ok = np.zeros(len(manifest), dtype=bool)
    bad = []
    for i, rel in enumerate(tqdm(manifest["path"], desc="Validating images", unit="img")):
        p = config.ROOT / rel
        img = read_image_bgr(p) if p.exists() else None
        if img is None or img.shape[0] < 32 or img.shape[1] < 32:
            bad.append(rel)
            if p.exists() and "extracted/hagrid" in rel:      # re-downloadable
                p.unlink(missing_ok=True)
        else:
            ok[i] = True
    if bad:
        log(f"WARNING: {len(bad)} unreadable/corrupted image(s) removed from the dataset (e.g. {bad[0]})")
        (config.PROCESSED_DIR / "corrupted_images.txt").write_text("\n".join(bad), encoding="utf-8")
    return manifest[ok].reset_index(drop=True)


def _signature(settings: dict) -> str:
    keys = ["datasets", "hagrid_source", "gesture_classes", "samples_per_class",
            "max_images_per_user_per_class", "random_state"]
    return stable_hash({k: settings[k] for k in keys})


def detect_classes(manifest: pd.DataFrame) -> dict[str, int]:
    return manifest["label"].value_counts().sort_index().to_dict()


def prepare_datasets(settings: dict, log: Log = print,
                     progress: Callable[[float, str], None] = lambda p, m: None,
                     force: bool = False) -> pd.DataFrame:
    """Return a validated manifest, downloading anything that is missing (and only that)."""
    sig = _signature(settings)
    if not force and MANIFEST_CSV.exists() and MANIFEST_META.exists():
        try:
            if json.loads(MANIFEST_META.read_text())["signature"] == sig:
                m = pd.read_csv(MANIFEST_CSV)
                if all((config.ROOT / p).exists() for p in m["path"]):
                    log(f"Dataset already prepared and verified locally ({len(m)} images) - no download needed.")
                    return m
        except (OSError, KeyError, json.JSONDecodeError, pd.errors.ParserError):
            pass

    rows: list[dict] = []
    for ds in settings["datasets"]:
        if ds == "hagrid":
            rows += _prepare_hagrid(settings, log, progress)
        elif ds == "leap":
            rows += _prepare_leap(settings, log)
        else:
            raise ValueError(f"Unknown dataset '{ds}'. Valid: hagrid, leap")
    if not rows:
        raise DatasetDownloadError("No dataset samples were selected. Check 'datasets' and 'gesture_classes'.",
                                   config.HAGRID_REPO)
    manifest = pd.DataFrame(rows).drop_duplicates("path")
    manifest = manifest[[(config.ROOT / p).exists() for p in manifest["path"]]].reset_index(drop=True)
    progress(32, "Validating images")
    manifest = validate_images(manifest, log)

    counts = detect_classes(manifest)
    too_few = {c: n for c, n in counts.items() if n < settings["min_samples_per_class"]}
    if too_few:
        raise RuntimeError(f"Classes with fewer than {settings['min_samples_per_class']} valid images: {too_few}")
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(MANIFEST_CSV, index=False)
    atomic_write_text(MANIFEST_META, json.dumps({"signature": sig, "created": now_iso(),
                                                  "n_images": len(manifest), "classes": counts}))
    log(f"Dataset ready: {len(manifest)} images, {len(counts)} classes")
    return manifest
