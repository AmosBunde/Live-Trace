"""Finding the same field of view, and the same cells, on a later day.

Between sessions the tissue sits a little differently under the microscope: shifted,
slightly rotated. The transform is written ``A(x) = B(R(x - c) + c + s)``: the point x in
session A is found in session B at the rotated, shifted position. ``c`` is the centre of
the field and vectors are (row, column).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from . import metrics, motion


def _rot(angle_deg: float) -> np.ndarray:
    th = np.deg2rad(angle_deg)
    return np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])


def warp(img: np.ndarray, angle_deg: float, shift) -> np.ndarray:
    """out(x) = img(R(x - c) + c + shift): bring a session-B image into session A's frame."""
    h, w = img.shape
    c = np.array([(h - 1) / 2.0, (w - 1) / 2.0])
    yy, xx = np.mgrid[0:h, 0:w]
    pts = np.stack([yy - c[0], xx - c[1]], axis=0).reshape(2, -1)
    src = _rot(angle_deg) @ pts + c[:, None] + np.asarray(shift, dtype=float)[:, None]
    out = ndimage.map_coordinates(img.astype(np.float32), src, order=1, mode="nearest")
    return out.reshape(h, w)


def _corr(a: np.ndarray, b: np.ndarray, border: int) -> float:
    a = a[border:-border, border:-border].ravel()
    b = b[border:-border, border:-border].ravel()
    return float(np.corrcoef(a, b)[0, 1])


def estimate_transform(
    ref: np.ndarray,
    img: np.ndarray,
    max_shift: int = 12,
    angles=(0.0,),
    sigma: float = 1.5,
) -> tuple[float, tuple[float, float], float]:
    """Rotation and shift that bring ``img`` (session B) onto ``ref`` (session A).

    Every candidate angle is tried; for each, the shift comes from the same
    cross-correlation that motion correction uses. Returns (angle, shift, score).
    """
    reg = motion.Registrar(ref, max_shift, sigma)
    best = (0.0, (0.0, 0.0), -np.inf)
    for ang in angles:
        turned = warp(img, ang, (0.0, 0.0))
        # turned(x) = ref(x - s'), and the shift in B's frame is R s'.
        s_dash = np.asarray(reg.estimate(turned))
        s = _rot(ang) @ s_dash
        score = _corr(ref, warp(img, ang, s), border=max_shift)
        if score > best[2]:
            best = (float(ang), (float(s[0]), float(s[1])), score)
    return best


def placement_error(shape, est_angle, est_shift, true_angle, true_shift) -> float:
    """Root-mean-square distance, over the field, between where the estimate puts each
    point and where it really is."""
    h, w = shape
    c = np.array([(h - 1) / 2.0, (w - 1) / 2.0])
    yy, xx = np.mgrid[0:h:8, 0:w:8]
    pts = np.stack([yy.ravel() - c[0], xx.ravel() - c[1]], axis=0)
    a = _rot(est_angle) @ pts + np.asarray(est_shift, dtype=float)[:, None]
    b = _rot(true_angle) @ pts + np.asarray(true_shift, dtype=float)[:, None]
    return float(np.sqrt(((a - b) ** 2).sum(axis=0).mean()))


def match_cells(
    fp_a: np.ndarray, fp_b: np.ndarray, angle_deg: float, shift, threshold: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    """Pair cells of session A with cells of session B by footprint similarity after
    bringing B into A's frame. Returns matching index arrays."""
    if len(fp_a) == 0 or len(fp_b) == 0:
        return np.array([], int), np.array([], int)
    moved = np.stack([warp(f, angle_deg, shift) for f in fp_b])
    cos = metrics.cosine_matrix(fp_a, moved)
    ia, ib = linear_sum_assignment(-cos)
    ok = cos[ia, ib] >= threshold
    return ia[ok], ib[ok]
