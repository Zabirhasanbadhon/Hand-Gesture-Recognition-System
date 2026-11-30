"""Landmark -> feature vector. The SAME function is used for training and prediction.

Input is a (21, 3) array in aspect-correct pixel units (x*w, y*h, z*w).
Output (FEATURE_VERSION 1) has 104 values:
  63  landmarks centred on the wrist and divided by hand size (wrist -> middle-finger MCP)
  20  distances (10 fingertip-fingertip, 5 fingertip-wrist, 5 fingertip-knuckle), in hand-size units
  21  angles: 15 finger-joint angles, 4 finger-spread angles, sin/cos of hand direction
Orientation is deliberately kept (thumbs-up vs thumbs-down must remain separable).
"""
from __future__ import annotations

import numpy as np

FEATURE_VERSION = 1

_CHAINS = {
    "thumb": [0, 1, 2, 3, 4], "index": [0, 5, 6, 7, 8], "middle": [0, 9, 10, 11, 12],
    "ring": [0, 13, 14, 15, 16], "pinky": [0, 17, 18, 19, 20],
}
_TIPS = [4, 8, 12, 16, 20]
_DIST_PAIRS = (
    [(a, b) for i, a in enumerate(_TIPS) for b in _TIPS[i + 1:]]      # 10 tip-tip
    + [(t, 0) for t in _TIPS]                                         # 5 tip-wrist
    + [(4, 5), (8, 5), (12, 9), (16, 13), (20, 17)]                   # thumb-tip->index MCP, tip->own MCP
)
_EPS = 1e-6


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < _EPS or nb < _EPS:
        return 0.0
    return float(np.arccos(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0)))


def normalize_landmarks(lm: np.ndarray, mirror: bool = False) -> np.ndarray | None:
    """Centre on wrist, scale by hand size. Returns None for degenerate hands."""
    lm = np.asarray(lm, dtype=np.float64).reshape(21, 3)
    p = lm - lm[0]
    size = np.linalg.norm(p[9])
    if size < _EPS:
        return None
    p = p / size
    if mirror:
        p[:, 0] = -p[:, 0]
    return p


def landmarks_to_features(lm: np.ndarray, mirror: bool = False) -> np.ndarray | None:
    p = normalize_landmarks(lm, mirror)
    if p is None:
        return None
    dists = [np.linalg.norm(p[a] - p[b]) for a, b in _DIST_PAIRS]

    joint_angles = []
    for chain in _CHAINS.values():
        for i in range(1, 4):
            joint_angles.append(_angle(p[chain[i - 1]] - p[chain[i]], p[chain[i + 1]] - p[chain[i]]) / np.pi)

    dirs = [p[c[4]] - p[c[1]] for c in _CHAINS.values()]
    spread = [_angle(dirs[i], dirs[i + 1]) / np.pi for i in range(4)]

    v = p[9] - p[0]
    theta = np.arctan2(v[1], v[0])
    feats = np.concatenate([p.ravel(), dists, joint_angles, spread, [np.sin(theta), np.cos(theta)]])
    return feats.astype(np.float32)


N_FEATURES = 104


def feature_names() -> list[str]:
    names = [f"lm{i}_{a}" for i in range(21) for a in "xyz"]
    names += [f"dist_{a}_{b}" for a, b in _DIST_PAIRS]
    names += [f"angle_{f}_{i}" for f in _CHAINS for i in range(1, 4)]
    names += [f"spread_{i}_{i + 1}" for i in range(4)] + ["dir_sin", "dir_cos"]
    return names


def build_feature_matrix(raw: np.ndarray, mirror: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """raw: (N, 63) flattened pixel-space landmarks. Returns (X, valid_mask)."""
    rows, ok = [], np.zeros(len(raw), dtype=bool)
    for i, r in enumerate(raw):
        f = landmarks_to_features(r.reshape(21, 3), mirror)
        if f is not None and np.all(np.isfinite(f)):
            rows.append(f)
            ok[i] = True
    X = np.vstack(rows) if rows else np.empty((0, N_FEATURES), dtype=np.float32)
    return X, ok
