"""The streaming pipeline: one frame in, one set of traces out.

It starts from a short initialization period, which gives it a template, a mean image
and a first set of cells. After that every frame is registered against the fixed
template and its traces are read with one precomputed solve. What the known cells do
not explain is collected at a reduced frame rate, and a worker thread looks through it
for cells that were silent during initialization. Cells found this way are merged a
fixed number of frames after the search was started, so a run gives the same answer
every time.

The per-frame step exists twice with one interface: ``NumpyEngine`` here, and
``livetrace_rs.Engine`` in Rust.
"""

from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace

import numpy as np
from scipy import fft as sfft

from . import motion, segment


class NumpyEngine:
    """Reference implementation of the per-frame step."""

    def __init__(self, template, max_shift, sigma, threads=1, keep_residual=True):
        self.reg = motion.Registrar(np.asarray(template, dtype=np.float32), max_shift, sigma)
        self.h, self.w = self.reg.shape
        self.threads = threads
        self.keep_residual = keep_residual
        p = self.h * self.w
        self.base = np.zeros(p, dtype=np.float32)
        self.m = None
        self.ginv = np.zeros((0, 0), dtype=np.float32)
        self._acc = np.zeros(p, dtype=np.float32)
        self._count = 0
        self._corrected = np.zeros((self.h, self.w), dtype=np.float32)

    def set_model(self, base, indptr, indices, values, npil, ginv):
        from scipy import sparse

        p = self.h * self.w
        n_cells = len(indptr) - 1
        m = sparse.csr_matrix((values, indices, indptr), shape=(n_cells, p), dtype=np.float32)
        self.npil = np.asarray(npil, dtype=np.float32)
        self.m, self.mt = m, m.T.tocsr()
        self.base = np.asarray(base, dtype=np.float32)
        self.ginv = np.asarray(ginv, dtype=np.float32)

    def process(self, frame):
        f = np.asarray(frame, dtype=np.float32)
        with sfft.set_workers(self.threads):
            dy, dx = self.reg.estimate(f)
        self._corrected = motion.shift_bilinear(f, (dy, dx))
        d = self._corrected.reshape(-1) - self.base
        v = self.m @ d
        if len(self.npil):
            v = np.append(v, np.float32(self.npil @ d))
        c = self.ginv @ v
        if self.keep_residual:
            n_cells = self.m.shape[0]
            r = d - self.mt @ c[:n_cells]
            if len(self.npil):
                r -= c[n_cells] * self.npil
            self._acc += r
            self._count += 1
        return float(dy), float(dx), c

    def take_residual(self):
        out = self._acc / max(self._count, 1)
        self._acc = np.zeros_like(self._acc)
        self._count = 0
        return out

    def last_corrected(self):
        return self._corrected


def make_engine(backend, template, max_shift, sigma, threads, keep_residual=True):
    if backend == "numpy":
        return NumpyEngine(template, max_shift, sigma, threads, keep_residual)
    if backend == "rust":
        import livetrace_rs

        return livetrace_rs.Engine(
            np.ascontiguousarray(template, dtype=np.float32),
            int(max_shift),
            float(sigma),
            int(threads),
            keep_residual,
        )
    raise ValueError(f"unknown backend {backend!r}")


def load_model(engine, comps: segment.Components, ridge: float = 1e-3) -> None:
    """Give an engine the current footprints and the matrix that solves for traces."""
    m = comps.matrix()
    g = (m @ m.T).toarray().astype(np.float64)
    g += ridge * np.eye(g.shape[0])
    ginv = np.linalg.inv(g).astype(np.float32)
    cells = comps.matrix(with_neuropil=False)
    npil = comps.npil if comps.npil is not None else np.zeros(0, dtype=np.float32)
    engine.set_model(
        np.ascontiguousarray(comps.base, dtype=np.float32),
        np.ascontiguousarray(cells.indptr, dtype=np.int64),
        np.ascontiguousarray(cells.indices, dtype=np.int64),
        np.ascontiguousarray(cells.data, dtype=np.float32),
        np.ascontiguousarray(npil, dtype=np.float32),
        np.ascontiguousarray(ginv),
    )


def prepare(init_frames, seg=segment.DEFAULT, max_shift=12, sigma=1.5):
    """The initialization: a template and a first set of cells from the first frames."""
    mc = motion.correct_offline(init_frames, max_shift=max_shift, n_iter=2, sigma=sigma)
    return mc, segment.detect(mc.corrected, seg)


def _copy(c: segment.Components) -> segment.Components:
    return segment.Components(c.shape, list(c.idx), list(c.val), c.base, c.npil)


class Stream:
    """A recording processed as it arrives."""

    def __init__(
        self,
        init_frames: np.ndarray,
        seg: segment.SegConfig = segment.DEFAULT,
        max_shift: int = 12,
        sigma: float = 1.5,
        backend: str = "numpy",
        threads: int = 4,
        find_new_cells: bool = True,
        search_every: int = 300,
        buffer_frames: int = 600,
        merge_lag: int = 30,
        prepared: tuple | None = None,
    ):
        started = time.perf_counter()
        if prepared is None:
            prepared = prepare(init_frames, seg, max_shift, sigma)
        mc, det = prepared
        det = segment.Detection(_copy(det.comps), det.traces, det.neuropil_trace)
        self.init_seconds = time.perf_counter() - started
        self.seg, self.comps = seg, det.comps
        self.template, self.init_shifts = mc.template, mc.shifts
        self.shape = init_frames.shape[1:]
        self.engine = make_engine(backend, mc.template, max_shift, sigma, threads, find_new_cells)
        load_model(self.engine, self.comps)
        self.frame = len(init_frames)
        self.births = [self.frame] * len(self.comps)  # frame from which a cell has a trace
        self.find_new_cells = find_new_cells
        self.search_every, self.merge_lag = search_every, merge_lag
        self.bin = seg.bin
        self.ring = np.zeros((buffer_frames // seg.bin, self.shape[0] * self.shape[1]), np.float32)
        self.ring_pos, self.ring_filled, self.since_bin = 0, 0, 0
        self.pool = ThreadPoolExecutor(max_workers=1) if find_new_cells else None
        self.pending: tuple[int, Future] | None = None
        self.searches = 0  # searches handed to the worker thread
        self.merges = 0  # search results taken back into the frame loop
        self.cells_added = 0
        # What the search was doing on each frame: "submit", "searching", "merge", "idle".
        self.frame_kinds: list[str] = []
        self.latencies: list[float] = []
        self.shifts: list[tuple[float, float]] = []

    # -- looking for new cells in what the current cells do not explain ---------------

    def _search(self, buf: np.ndarray, known: segment.Components) -> segment.Components:
        cfg = replace(self.seg, bin=1, sweeps=2)
        movie = buf.reshape(buf.shape[0], *self.shape)
        return segment.detect(movie, cfg, neuropil=False, avoid=known).comps

    def _collect(self) -> None:
        self.since_bin += 1
        if self.since_bin < self.bin:
            return
        self.since_bin = 0
        self.ring[self.ring_pos] = self.engine.take_residual()
        self.ring_pos = (self.ring_pos + 1) % len(self.ring)
        self.ring_filled = min(self.ring_filled + 1, len(self.ring))

    def _maybe_search(self) -> str:
        if self.pending is not None:
            due, fut = self.pending
            if self.frame < due:
                return "searching"
            self._merge(fut.result())  # waits here if the search is not finished
            self.pending = None
            return "merge"
        if self.frame % self.search_every == 0 and self.ring_filled == len(self.ring):
            order = np.r_[self.ring_pos : len(self.ring), 0 : self.ring_pos]
            snapshot = self.ring[order].copy()
            known = _copy(self.comps)
            self.searches += 1
            self.pending = (
                self.frame + self.merge_lag,
                self.pool.submit(self._search, snapshot, known),
            )
            return "submit"
        return "idle"

    def _merge(self, new: segment.Components) -> None:
        self.merges += 1
        if len(new) == 0:
            return
        cen = self.comps.centroids() if len(self.comps) else np.zeros((0, 2))
        added = 0
        for (cy, cx), idx, val in zip(new.centroids(), new.idx, new.val):
            if len(cen) and (((cen - (cy, cx)) ** 2).sum(axis=1)).min() < self.seg.radius**2:
                continue
            self.comps.idx.append(idx)
            self.comps.val.append(val)
            self.births.append(self.frame)
            cen = np.vstack([cen, [cy, cx]])
            added += 1
        self.cells_added += added
        if added:
            load_model(self.engine, self.comps)

    # -- the frame loop -----------------------------------------------------------------

    def process(self, frame: np.ndarray) -> np.ndarray:
        """Returns the traces of all cells known at this frame."""
        t0 = time.perf_counter()
        dy, dx, c = self.engine.process(frame)
        n_cells = len(self.comps)
        if self.find_new_cells:
            self._collect()
            kind = self._maybe_search()
        else:
            kind = "idle"
        self.frame_kinds.append(kind)
        self.frame += 1
        self.latencies.append(time.perf_counter() - t0)
        self.shifts.append((dy, dx))
        return np.asarray(c[:n_cells])

    def run(self, frames: np.ndarray) -> np.ndarray:
        """Process a block of frames. Returns (cells at the end, frames), NaN before a
        cell was found."""
        rows = []
        for f in frames:
            rows.append(self.process(f))
        out = np.full((len(self.comps), len(frames)), np.nan, dtype=np.float32)
        for t, r in enumerate(rows):
            out[: len(r), t] = r
        return out

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=True)
