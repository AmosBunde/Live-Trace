"""Simulated two-photon recordings with exact ground truth.

A population of cells sits on a canvas larger than the field of view, so that motion
brings real tissue into the frame and never an empty edge. Each frame is the scene in
photons, shifted by that frame's motion, cropped to the field, and then counted: Poisson
noise plus a small read noise.

Convention for motion: ``observed(x) = scene(x - shift)``, with ``shift = (dy, dx)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy import sparse

# The largest shift the simulator produces, in pixels per axis. The pipelines search
# 12 pixels either side of their template, and a template sits up to a couple of pixels
# from the scene, so motion is kept far enough inside that every frame can be registered.
MOTION_LIMIT = 9.0


@dataclass(frozen=True)
class SimConfig:
    height: int = 160
    width: int = 160
    n_cells: int = 60  # expected number of cells inside the field
    radius: float = 4.5  # pixels
    n_frames: int = 3000
    fps: float = 30.0
    photons: float = 1.0  # peak photons per pixel per frame from a cell at rest
    motion_sd: float = 2.0  # pixels, stationary standard deviation per axis
    motion_rho: float = 0.95  # frame-to-frame correlation of the motion
    tau: float = 0.7  # seconds, decay of the calcium signal
    rate_lo: float = 0.05  # spikes per second
    rate_hi: float = 0.5
    amp_lo: float = 0.6  # change in fluorescence per spike, as a fraction of rest
    amp_hi: float = 1.2
    neuropil: float = 0.4  # background at rest, relative to a cell's peak at rest
    neuropil_mod: float = 0.15  # how far the background follows the population
    read_noise: float = 0.05  # photons, standard deviation
    min_dist: float = 6.0  # pixels between cell centres
    margin: int = 16  # canvas border outside the field
    seed: int = 0


@dataclass
class Population:
    """Cells on the canvas. Coordinates are canvas coordinates (row, column)."""

    centres: np.ndarray  # (N, 2)
    axes: np.ndarray  # (N, 2) semi-axes in pixels
    angles: np.ndarray  # (N,) orientation in radians
    f0: np.ndarray  # (N,) brightness at rest, relative
    rates: np.ndarray  # (N,) spikes per second
    amps: np.ndarray  # (N,)
    ids: np.ndarray  # (N,) identity that survives across sessions
    depth_gain: np.ndarray = field(default=None)  # (N,) used by the volume simulator

    def __post_init__(self) -> None:
        if self.depth_gain is None:
            self.depth_gain = np.ones(len(self.ids))

    def __len__(self) -> int:
        return len(self.ids)


@dataclass
class Recording:
    movie: np.ndarray  # (T, H, W) uint16, photon counts
    footprints: np.ndarray  # (N, H, W) float32, each cell's shape in the field, peak 1
    traces: np.ndarray  # (N, T) float32, true noiseless fluorescence in photons at peak
    shifts: np.ndarray  # (T, 2) float64, true motion (dy, dx)
    ids: np.ndarray  # (N,) identities
    core: np.ndarray  # (N,) bool, cell centre lies inside the field
    visible: np.ndarray  # (N,) fraction of each footprint inside the field
    background: np.ndarray  # (H, W) float32, neuropil at rest in photons
    config: SimConfig


def make_population(cfg: SimConfig, rng: np.random.Generator) -> Population:
    """Place cells on the canvas at the density the config asks for inside the field."""
    canvas_h = cfg.height + 2 * cfg.margin
    canvas_w = cfg.width + 2 * cfg.margin
    target = round(cfg.n_cells * (canvas_h * canvas_w) / (cfg.height * cfg.width))
    centres: list[tuple[float, float]] = []
    attempts = 0
    while len(centres) < target and attempts < 200 * target:
        attempts += 1
        y = rng.uniform(0, canvas_h)
        x = rng.uniform(0, canvas_w)
        if all((y - cy) ** 2 + (x - cx) ** 2 >= cfg.min_dist**2 for cy, cx in centres):
            centres.append((y, x))
    n = len(centres)
    return Population(
        centres=np.asarray(centres, dtype=np.float64).reshape(n, 2),
        axes=cfg.radius * rng.uniform(0.8, 1.2, size=(n, 2)),
        angles=rng.uniform(0, np.pi, size=n),
        f0=rng.uniform(0.6, 1.4, size=n),
        rates=np.exp(rng.uniform(np.log(cfg.rate_lo), np.log(cfg.rate_hi), size=n)),
        amps=rng.uniform(cfg.amp_lo, cfg.amp_hi, size=n),
        ids=np.arange(n),
    )


def footprint_stack(pop: Population, canvas_h: int, canvas_w: int) -> np.ndarray:
    """Each cell as an elliptical bump with peak 1, on the canvas. Shape (N, Hc, Wc)."""
    out = np.zeros((len(pop), canvas_h, canvas_w), dtype=np.float32)
    for i in range(len(pop)):
        cy, cx = pop.centres[i]
        a, b = pop.axes[i]
        reach = int(np.ceil(max(a, b))) + 1
        y0, y1 = max(0, int(cy) - reach), min(canvas_h, int(cy) + reach + 2)
        x0, x1 = max(0, int(cx) - reach), min(canvas_w, int(cx) + reach + 2)
        if y0 >= y1 or x0 >= x1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dy, dx = yy - cy, xx - cx
        ct, st = np.cos(pop.angles[i]), np.sin(pop.angles[i])
        u = (ct * dx + st * dy) / a
        v = (-st * dx + ct * dy) / b
        d2 = u * u + v * v
        bump = np.exp(-2.0 * d2)  # falls to 13% at the semi-axis
        bump[d2 > 1.0] = 0.0
        out[i, y0:y1, x0:x1] = bump
    return out


def calcium(pop: Population, cfg: SimConfig, rng: np.random.Generator) -> np.ndarray:
    """Fluorescence relative to rest for every cell: 1 at rest, higher after spikes."""
    n, t = len(pop), cfg.n_frames
    spikes = rng.poisson(pop.rates[:, None] / cfg.fps, size=(n, t)).astype(np.float64)
    gamma = np.exp(-1.0 / (cfg.tau * cfg.fps))
    c = np.zeros((n, t))
    state = np.zeros(n)
    for k in range(t):
        state = gamma * state + pop.amps * spikes[:, k]
        c[:, k] = state
    return 1.0 + c


def motion(cfg: SimConfig, rng: np.random.Generator) -> np.ndarray:
    """Correlated random walk, clipped so the field never leaves the canvas and no
    shift falls outside what the pipelines search (``MOTION_LIMIT``)."""
    s = np.zeros((cfg.n_frames, 2))
    if cfg.motion_sd <= 0:
        return s
    step = np.sqrt(1.0 - cfg.motion_rho**2) * cfg.motion_sd
    state = rng.normal(0, cfg.motion_sd, size=2)
    for k in range(cfg.n_frames):
        state = cfg.motion_rho * state + step * rng.normal(size=2)
        s[k] = state
    limit = min(cfg.margin - 3, MOTION_LIMIT)
    return np.clip(s, -limit, limit)


def fourier_shift(img: np.ndarray, shift: tuple[float, float]) -> np.ndarray:
    """Shift an image by a fraction of a pixel, wrapping at the edges."""
    h, w = img.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    ramp = np.exp(-2j * np.pi * (fy * shift[0] + fx * shift[1]))
    return np.fft.irfft2(np.fft.rfft2(img) * ramp, s=(h, w))


def render(
    pop: Population,
    cfg: SimConfig,
    rng: np.random.Generator,
    shifts: np.ndarray | None = None,
) -> Recording:
    """Turn a population into a recording."""
    hc, wc = cfg.height + 2 * cfg.margin, cfg.width + 2 * cfg.margin
    m = cfg.margin
    stack = footprint_stack(pop, hc, wc)
    rel = calcium(pop, cfg, rng)  # (N, T), 1 at rest
    gain = (pop.f0 * pop.depth_gain)[:, None] * cfg.photons
    traces = (rel * gain).astype(np.float32)  # photons at the footprint peak
    if shifts is None:
        shifts = motion(cfg, rng)

    # Neuropil: a smooth image that rises and falls with the population.
    yy, xx = np.mgrid[0:hc, 0:wc]
    phase = rng.uniform(0, 2 * np.pi, size=4)
    smooth = 1.0 + 0.25 * (
        np.sin(2 * np.pi * yy / hc + phase[0]) * np.cos(2 * np.pi * xx / wc + phase[1])
        + 0.5 * np.sin(4 * np.pi * xx / wc + phase[2]) * np.cos(2 * np.pi * yy / hc + phase[3])
    )
    bg = (cfg.neuropil * cfg.photons * smooth).astype(np.float64)
    pop_mean = rel.mean(axis=0)
    bg_mod = 1.0 + cfg.neuropil_mod * (pop_mean - pop_mean.mean()) / max(pop_mean.std(), 1e-9)

    a = sparse.csr_matrix(stack.reshape(len(pop), -1).T.astype(np.float64))  # (P, N)
    movie = np.empty((cfg.n_frames, cfg.height, cfg.width), dtype=np.uint16)
    chunk = 200
    for start in range(0, cfg.n_frames, chunk):
        stop = min(cfg.n_frames, start + chunk)
        scene = np.asarray(a @ traces[:, start:stop].astype(np.float64)).T.reshape(-1, hc, wc)
        for j in range(stop - start):
            k = start + j
            frame = scene[j] + bg * bg_mod[k]
            if shifts[k, 0] != 0 or shifts[k, 1] != 0:
                frame = fourier_shift(frame, (shifts[k, 0], shifts[k, 1]))
            frame = np.clip(frame[m : m + cfg.height, m : m + cfg.width], 0, None)
            counts = rng.poisson(frame) + rng.normal(0, cfg.read_noise, size=frame.shape)
            movie[k] = np.clip(np.rint(counts), 0, 65535).astype(np.uint16)

    field_fp = stack[:, m : m + cfg.height, m : m + cfg.width]
    total = stack.reshape(len(pop), -1).sum(axis=1)
    visible = field_fp.reshape(len(pop), -1).sum(axis=1) / np.maximum(total, 1e-9)
    cy, cx = pop.centres[:, 0] - m, pop.centres[:, 1] - m
    core = (cy >= 0) & (cy < cfg.height) & (cx >= 0) & (cx < cfg.width)
    return Recording(
        movie=movie,
        footprints=np.ascontiguousarray(field_fp),
        traces=traces,
        shifts=shifts,
        ids=pop.ids.copy(),
        core=core,
        visible=visible,
        background=bg[m : m + cfg.height, m : m + cfg.width].astype(np.float32),
        config=cfg,
    )


def simulate(cfg: SimConfig) -> Recording:
    rng = np.random.default_rng(cfg.seed)
    return render(make_population(cfg, rng), cfg, rng)


@dataclass(frozen=True)
class SessionChange:
    shift: tuple[float, float] = (0.0, 0.0)  # (dy, dx) of the tissue in the field
    angle_deg: float = 0.0  # rotation about the centre of the field
    replaced: float = 0.2  # fraction of cells that disappear, and as many new ones
    brightness: float = 1.0


def later_session(
    pop: Population, cfg: SimConfig, change: SessionChange, rng: np.random.Generator
) -> Population:
    """The same tissue on a later day: moved, rotated, with some cells replaced."""
    hc, wc = cfg.height + 2 * cfg.margin, cfg.width + 2 * cfg.margin
    centre = np.array([(hc - 1) / 2.0, (wc - 1) / 2.0])
    th = np.deg2rad(change.angle_deg)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])  # acts on (y, x)
    moved = (pop.centres - centre) @ rot.T + centre + np.asarray(change.shift)
    n = len(pop)
    n_swap = round(change.replaced * n)
    keep = np.ones(n, dtype=bool)
    keep[rng.choice(n, size=n_swap, replace=False)] = False
    fresh = make_population(replace(cfg, n_cells=max(1, int(cfg.n_cells * 2))), rng)
    # New cells go where they do not collide with the cells that stayed.
    chosen = []
    for j in range(len(fresh)):
        if len(chosen) == n_swap:
            break
        d2 = ((moved[keep] - fresh.centres[j]) ** 2).sum(axis=1)
        d2n = [((fresh.centres[j] - fresh.centres[i]) ** 2).sum() for i in chosen]
        if (d2.size == 0 or d2.min() >= cfg.min_dist**2) and all(v >= cfg.min_dist**2 for v in d2n):
            chosen.append(j)
    chosen = np.asarray(chosen, dtype=int)
    next_id = int(pop.ids.max()) + 1
    return Population(
        centres=np.vstack([moved[keep], fresh.centres[chosen]]),
        axes=np.vstack([pop.axes[keep], fresh.axes[chosen]]),
        # A rotation of the tissue turns each cell's long axis with it. ``rot`` acts on
        # (row, column) and ``angles`` is measured from the column axis towards the row
        # axis (see footprint_stack), so the same rotation lowers the angle by ``th``.
        angles=np.concatenate([pop.angles[keep] - th, fresh.angles[chosen]]),
        f0=np.concatenate([pop.f0[keep] * change.brightness, fresh.f0[chosen]]),
        rates=np.concatenate([pop.rates[keep], fresh.rates[chosen]]),
        amps=np.concatenate([pop.amps[keep], fresh.amps[chosen]]),
        ids=np.concatenate([pop.ids[keep], next_id + np.arange(len(chosen))]),
    )
