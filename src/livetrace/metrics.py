"""Scoring against ground truth."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between two stacks of footprints, (Ka, H, W) and (Kb, H, W)."""
    fa = a.reshape(len(a), -1).astype(np.float64)
    fb = b.reshape(len(b), -1).astype(np.float64)
    na = np.maximum(np.linalg.norm(fa, axis=1, keepdims=True), 1e-12)
    nb = np.maximum(np.linalg.norm(fb, axis=1, keepdims=True), 1e-12)
    return (fa / na) @ (fb / nb).T


@dataclass
class Match:
    found: np.ndarray  # indices into the found footprints
    truth: np.ndarray  # matching indices into the true footprints
    precision: float
    recall: float
    f1: float


def match_footprints(
    found: np.ndarray, truth: np.ndarray, core: np.ndarray, threshold: float = 0.5
) -> Match:
    """One-to-one matching of found cells to true cells.

    Precision counts a found cell as right if it matches any true cell, including one
    that is only partly inside the field. Recall is over the cells whose centre is
    inside the field.
    """
    if len(found) == 0 or len(truth) == 0:
        return Match(np.array([], int), np.array([], int), 0.0, 0.0, 0.0)
    cos = cosine_matrix(found, truth)
    rows, cols = linear_sum_assignment(-cos)
    ok = cos[rows, cols] >= threshold
    rows, cols = rows[ok], cols[ok]
    precision = len(rows) / len(found)
    n_core = int(core.sum())
    recall = float(core[cols].sum()) / n_core if n_core else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return Match(rows, cols, float(precision), float(recall), float(f1))


def overlap_fraction(truth: np.ndarray) -> np.ndarray:
    """For each true cell, the share of its footprint that a neighbor also covers."""
    flat = truth.reshape(len(truth), -1)
    on = flat > 0
    cover = on.sum(axis=0)
    shared = (flat * (cover[None, :] > 1)).sum(axis=1)
    return shared / np.maximum(flat.sum(axis=1), 1e-12)


def pearson_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Correlation between matching rows, ignoring frames where either is missing."""
    out = np.full(len(a), np.nan)
    for k in range(len(a)):
        ok = np.isfinite(a[k]) & np.isfinite(b[k])
        if ok.sum() > 10 and a[k][ok].std() > 0 and b[k][ok].std() > 0:
            out[k] = np.corrcoef(a[k][ok], b[k][ok])[0, 1]
    return out


def trace_snr(trace: np.ndarray) -> float:
    """Peak response over the noise estimated from frame-to-frame differences."""
    ok = trace[np.isfinite(trace)]
    if len(ok) < 3:
        return float("nan")
    noise = np.std(np.diff(ok)) / np.sqrt(2.0)
    return float((np.percentile(ok, 99.5) - np.median(ok)) / max(noise, 1e-12))


def bootstrap_ci(values, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% bootstrap interval."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
