"""Finding cells and separating the ones that overlap.

The movie is modelled as a sum of components. Each cell is one component: a footprint
(where it is) times a trace (how bright it is over time). One more component, spread
over the whole field, carries the neuropil.

Cells are found greedily, brightest transient first. Each new cell is fitted as a
rank-one piece of what the model has not yet explained, then subtracted, so a dimmer
neighbor under it becomes visible. Afterwards every footprint and trace is refitted in
turn against the others, which is what separates overlapping cells.

Arrays are (time, pixel) and the unexplained remainder ``R`` is kept explicitly, so
every update is a small dense operation on one cell's pixels.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage, sparse


@dataclass(frozen=True)
class SegConfig:
    radius: float = 4.5  # expected cell radius in pixels
    bin: int = 4  # frames averaged together before detection
    snr_min: float = 5.0  # a component's peak response over its noise
    max_cells: int = 400
    patience: int = 10  # stop after this many rejected candidates in a row
    sweeps: int = 6  # rounds of refitting
    smooth_t: float = 1.5  # temporal smoothing for the detection statistic, in bins
    merge_cos: float = 0.4
    merge_corr: float = 0.7


DEFAULT = SegConfig()


@dataclass
class Components:
    shape: tuple[int, int]
    idx: list[np.ndarray] = field(default_factory=list)  # flat pixel indices per cell
    val: list[np.ndarray] = field(default_factory=list)  # weights, unit length
    base: np.ndarray | None = None  # (P,) mean image
    npil: np.ndarray | None = None  # (P,) neuropil footprint, unit length

    def __len__(self) -> int:
        return len(self.idx)

    def dense(self) -> np.ndarray:
        out = np.zeros((len(self), self.shape[0] * self.shape[1]), dtype=np.float32)
        for k, (i, v) in enumerate(zip(self.idx, self.val)):
            out[k, i] = v
        return out.reshape(len(self), *self.shape)

    def matrix(self, with_neuropil: bool = True) -> sparse.csr_matrix:
        """Rows are components, columns are pixels. The neuropil row comes last."""
        p = self.shape[0] * self.shape[1]
        rows = [np.full(len(i), k) for k, i in enumerate(self.idx)]
        cols = list(self.idx)
        vals = list(self.val)
        n = len(self)
        if with_neuropil and self.npil is not None:
            rows.append(np.full(p, n))
            cols.append(np.arange(p))
            vals.append(self.npil)
            n += 1
        if not rows:
            return sparse.csr_matrix((0, p), dtype=np.float32)
        return sparse.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n, p),
            dtype=np.float32,
        )

    def centroids(self) -> np.ndarray:
        w = self.shape[1]
        out = np.zeros((len(self), 2))
        for k, (i, v) in enumerate(zip(self.idx, self.val)):
            s = v.sum()
            out[k] = ((i // w) * v).sum() / s, ((i % w) * v).sum() / s
        return out


def bin_time(y: np.ndarray, b: int) -> np.ndarray:
    t = (y.shape[0] // b) * b
    return y[:t].reshape(t // b, b, *y.shape[1:]).mean(axis=1, dtype=np.float32)


def diff_noise(x: np.ndarray, axis: int = 0) -> np.ndarray:
    """Noise level from frame-to-frame differences, which slow signals barely touch."""
    return np.std(np.diff(x, axis=axis), axis=axis) / np.sqrt(2.0)


def _white_gain(sigma: float) -> float:
    """Standard deviation left after a Gaussian filter of width sigma on white noise."""
    return 1.0 if sigma <= 0 else (2.0 * sigma * np.sqrt(np.pi)) ** -0.5


def _disc(shape: tuple[int, int], cy: float, cx: float, r: float) -> np.ndarray:
    h, w = shape
    y0, y1 = max(0, int(np.floor(cy - r))), min(h, int(np.ceil(cy + r)) + 1)
    x0, x1 = max(0, int(np.floor(cx - r))), min(w, int(np.ceil(cx + r)) + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    keep = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    return (yy[keep] * w + xx[keep]).astype(np.intp)


class _Detector:
    """State for one detection run over a binned, mean-subtracted movie."""

    def __init__(self, r: np.ndarray, shape: tuple[int, int], cfg: SegConfig):
        self.r, self.shape, self.cfg = r, shape, cfg
        self.h, self.w = shape
        self.sig = np.maximum(diff_noise(r, axis=0), 1e-6).astype(np.float32)
        self.ss = cfg.radius / 2.0
        self.gain = 1.0 / (_white_gain(self.ss) ** 2 * _white_gain(cfg.smooth_t))
        self.halo = int(np.ceil(3 * self.ss)) + 1
        self.win = int(np.ceil(1.8 * cfg.radius))
        self.z = self._stat(0, self.h, 0, self.w)
        self.rho = self._energy(self.z)
        self.dead = np.zeros(shape, dtype=bool)

    def _stat(self, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        block = (self.r / self.sig).reshape(-1, self.h, self.w)[:, y0:y1, x0:x1]
        z = ndimage.gaussian_filter(
            block, sigma=(self.cfg.smooth_t, self.ss, self.ss), mode="nearest"
        )
        return z * self.gain

    @staticmethod
    def _energy(z: np.ndarray) -> np.ndarray:
        return np.square(np.clip(z - 2.0, 0, None)).sum(axis=0)

    def refresh(self, y0: int, y1: int, x0: int, x1: int) -> None:
        """Recompute the statistic where the remainder just changed."""
        ey0, ey1 = max(0, y0 - self.halo), min(self.h, y1 + self.halo)
        ex0, ex1 = max(0, x0 - self.halo), min(self.w, x1 + self.halo)
        z = self._stat(ey0, ey1, ex0, ex1)
        iy0, iy1 = max(0, y0 - 1), min(self.h, y1 + 1)
        ix0, ix1 = max(0, x0 - 1), min(self.w, x1 + 1)
        inner = z[:, iy0 - ey0 : iy1 - ey0, ix0 - ex0 : ix1 - ex0]
        self.z[:, iy0:iy1, ix0:ix1] = inner
        self.rho[iy0:iy1, ix0:ix1] = self._energy(inner)
        self.rho[self.dead] = 0.0

    def accept(self, a: np.ndarray, c: np.ndarray) -> bool:
        """Is this a cell: a clear response and a plausible size."""
        cfg = self.cfg
        if a.max() <= 0:
            return False
        area = float((a > 0.2 * a.max()).sum())
        expected = np.pi * cfg.radius**2
        if not 0.2 * expected <= area <= 2.5 * expected:
            return False
        noise = diff_noise(c) * _white_gain(cfg.smooth_t)
        peak = ndimage.gaussian_filter1d(c, cfg.smooth_t, mode="nearest").max()
        return bool(peak / max(noise, 1e-9) >= cfg.snr_min)

    def candidate(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Fit a rank-one piece of the remainder around the strongest point."""
        p = int(np.argmax(self.rho))
        if self.rho.flat[p] <= 0:
            return None
        y, x = divmod(p, self.w)
        idx = _disc(self.shape, y, x, self.win)
        rp = self.r[:, idx]
        c = self.z[:, y, x].astype(np.float32).copy()
        a = np.zeros(len(idx), dtype=np.float32)
        for _ in range(5):
            cc = float(c @ c)
            if cc <= 0:
                break
            a = np.clip(rp.T @ c / cc, 0, None)
            aa = float(a @ a)
            if aa <= 0:
                break
            c = rp @ a / aa
        norm = float(np.linalg.norm(a))
        if norm > 0:
            a, c = a / norm, c * norm
        self.last = (y, x)
        return idx, a, c

    def kill(self) -> None:
        y, x = self.last
        d = _disc(self.shape, y, x, max(1.0, self.cfg.radius / 2))
        self.dead.flat[d] = True
        self.rho.flat[d] = 0.0


def _refit(r: np.ndarray, idx: np.ndarray, a: np.ndarray, c: np.ndarray, rounds: int = 1):
    """Refit one cell against the remainder with every other cell held fixed."""
    rk = r[:, idx] + np.outer(c, a)
    for _ in range(rounds):
        cc = float(c @ c)
        if cc <= 0:
            break
        a = np.clip(rk.T @ c / cc, 0, None).astype(np.float32)
        aa = float(a @ a)
        if aa <= 0:
            break
        c = (rk @ a / aa).astype(np.float32)
    norm = float(np.linalg.norm(a))
    if norm > 0:
        a, c = a / norm, c * norm
    r[:, idx] = rk - np.outer(c, a)
    return a, c


@dataclass
class Detection:
    comps: Components
    traces: np.ndarray  # (K, Tb) at the binned rate
    neuropil_trace: np.ndarray  # (Tb,)


def detect(
    movie: np.ndarray,
    cfg: SegConfig = None,
    neuropil: bool = True,
    subtract_mean: bool = True,
    avoid: Components | None = None,
) -> Detection:
    """Find cells in a motion-corrected movie of shape (T, H, W).

    ``avoid`` lists cells that are already known. Candidates that land on one are
    dropped. The streaming pipeline uses this when it looks for new cells in what its
    current cells do not explain.
    """
    cfg = cfg or DEFAULT
    shape = movie.shape[1:]
    p = shape[0] * shape[1]
    yb = bin_time(movie, cfg.bin) if cfg.bin > 1 else movie.astype(np.float32)
    base = yb.mean(axis=0).reshape(p) if subtract_mean else np.zeros(p, dtype=np.float32)
    r = yb.reshape(yb.shape[0], p) - base
    del yb

    f = np.zeros(r.shape[0], dtype=np.float32)
    a_np = np.zeros(p, dtype=np.float32)
    if neuropil:
        f = r.mean(axis=1)
        f = f - f.mean()
        a_np = np.clip(r.T @ f / max(float(f @ f), 1e-12), 0, None).astype(np.float32)
        r -= np.outer(f, a_np)

    det = _Detector(r, shape, cfg)
    if avoid is not None and len(avoid):
        for cy, cx in avoid.centroids():
            det.dead.flat[_disc(shape, cy, cx, cfg.radius)] = True
        det.rho[det.dead] = 0.0

    idxs: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    cs: list[np.ndarray] = []
    fails = 0
    while len(idxs) < cfg.max_cells and fails < cfg.patience:
        cand = det.candidate()
        if cand is None:
            break
        idx, a, c = cand
        if not det.accept(a, c):
            det.kill()
            fails += 1
            continue
        fails = 0
        keep = a > 0
        idx, a = idx[keep], a[keep]
        r[:, idx] -= np.outer(c, a)
        idxs.append(idx)
        vals.append(a)
        cs.append(c)
        ys, xs = idx // shape[1], idx % shape[1]
        det.refresh(int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1)

    # Refit every cell in turn. On the first round each cell may claim any pixel within
    # reach of its centre, which lets a footprint grow into its true shape.
    comps = Components(shape, idxs, vals)
    for sweep in range(cfg.sweeps):
        for k in range(len(comps)):
            if sweep == 0:
                cy, cx = comps.centroids()[k]
                new_idx = _disc(shape, cy, cx, 1.7 * cfg.radius)
                r[:, comps.idx[k]] += np.outer(cs[k], comps.val[k])
                comps.idx[k], comps.val[k] = new_idx, np.zeros(len(new_idx), dtype=np.float32)
                rk = r[:, new_idx]
                c = cs[k]
                a = np.clip(rk.T @ c / max(float(c @ c), 1e-12), 0, None).astype(np.float32)
                norm = float(np.linalg.norm(a))
                if norm > 0:
                    a = a / norm
                    c = (rk @ a).astype(np.float32)
                else:
                    c = np.zeros_like(c)
                r[:, new_idx] = rk - np.outer(c, a)
                comps.val[k], cs[k] = a, c
            else:
                comps.val[k], cs[k] = _refit(r, comps.idx[k], comps.val[k], cs[k])
        if neuropil:
            r += np.outer(f, a_np)
            a_np = np.clip(r.T @ f / max(float(f @ f), 1e-12), 0, None)
            a_np = (
                ndimage.gaussian_filter(a_np.reshape(shape), 2 * cfg.radius, mode="nearest")
                .reshape(p)
                .astype(np.float32)
            )
            f = (r @ a_np / max(float(a_np @ a_np), 1e-12)).astype(np.float32)
            r -= np.outer(f, a_np)
        if sweep == 1:
            _merge(r, comps, cs, cfg)

    # Keep what still looks like a cell after refitting.
    good = [k for k in range(len(comps)) if det.accept(comps.val[k], cs[k])]
    out = Components(shape, [], [], base=base)
    for k in good:
        nz = comps.val[k] > 0
        out.idx.append(comps.idx[k][nz])
        out.val.append(comps.val[k][nz] / np.linalg.norm(comps.val[k][nz]))
    if neuropil:
        n = float(np.linalg.norm(a_np))
        out.npil = (a_np / n).astype(np.float32) if n > 0 else None
        f = f * n
    traces = np.asarray([cs[k] for k in good], dtype=np.float32).reshape(len(good), r.shape[0])
    return Detection(out, traces, f)


def _merge(r: np.ndarray, comps: Components, cs: list[np.ndarray], cfg: SegConfig) -> None:
    """Two components on the same cell: keep the stronger and let it absorb the other."""
    if len(comps) < 2:
        return
    cen = comps.centroids()
    dense = {k: dict(zip(comps.idx[k].tolist(), comps.val[k].tolist())) for k in range(len(comps))}
    drop: set[int] = set()
    for i in range(len(comps)):
        for j in range(i + 1, len(comps)):
            if i in drop or j in drop:
                continue
            if ((cen[i] - cen[j]) ** 2).sum() > (1.5 * cfg.radius) ** 2:
                continue
            cos = sum(v * dense[j].get(q, 0.0) for q, v in dense[i].items())
            if cos < cfg.merge_cos:
                continue
            if np.corrcoef(cs[i], cs[j])[0, 1] < cfg.merge_corr:
                continue
            weak = i if float(cs[i] @ cs[i]) < float(cs[j] @ cs[j]) else j
            drop.add(weak)
    for k in sorted(drop, reverse=True):
        r[:, comps.idx[k]] += np.outer(cs[k], comps.val[k])
        del comps.idx[k], comps.val[k], cs[k]


def extract(corrected: np.ndarray, comps: Components, ridge: float = 1e-3):
    """Traces at the full frame rate: every frame solved against all footprints at once.

    Returns (cell traces (K, T), neuropil trace (T,) or None).
    """
    t = corrected.shape[0]
    d = corrected.reshape(t, -1) - comps.base
    m = comps.matrix()
    g = (m @ m.T).toarray().astype(np.float64)
    g += ridge * np.eye(g.shape[0])
    v = np.asarray(m @ d.T, dtype=np.float64)  # (K+1, T)
    c = np.linalg.solve(g, v)
    k = len(comps)
    return c[:k].astype(np.float32), (c[k].astype(np.float32) if c.shape[0] > k else None)


def roi_mean(corrected: np.ndarray, comps: Components, level: float = 0.3) -> np.ndarray:
    """The plain alternative: average the pixels of each cell, ignoring its neighbors."""
    t = corrected.shape[0]
    d = corrected.reshape(t, -1) - comps.base
    out = np.zeros((len(comps), t), dtype=np.float32)
    for k, (i, v) in enumerate(zip(comps.idx, comps.val)):
        out[k] = d[:, i[v >= level * v.max()]].mean(axis=1)
    return out
