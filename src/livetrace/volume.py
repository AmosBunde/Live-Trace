"""Placing one imaging plane inside a reference volume.

Cells have a depth. A plane at depth z0 sees each cell dimmed by how far it is from
the plane. The reference stack is one averaged image per depth. To locate a plane, its
image is registered against every image of the stack and the best match is refined to a
fraction of a plane.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import motion, sim


def depths(pop: sim.Population, n_planes: int, rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(0, n_planes - 1, size=len(pop))


def at_depth(pop: sim.Population, z: np.ndarray, z0: float, sigma_z: float) -> sim.Population:
    gain = np.exp(-0.5 * ((z - z0) / sigma_z) ** 2)
    return replace(pop, depth_gain=gain)


def reference_stack(
    pop: sim.Population,
    z: np.ndarray,
    cfg: sim.SimConfig,
    n_planes: int,
    sigma_z: float,
    frames_per_plane: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """One averaged image per depth, taken without motion."""
    still = replace(cfg, n_frames=frames_per_plane, motion_sd=0.0)
    stack = np.empty((n_planes, cfg.height, cfg.width), dtype=np.float32)
    for k in range(n_planes):
        rec = sim.render(at_depth(pop, z, float(k), sigma_z), still, rng)
        stack[k] = rec.movie.mean(axis=0)
    return stack


def locate(stack: np.ndarray, img: np.ndarray, max_shift: int = 12, sigma: float = 1.5):
    """Depth and shift of ``img`` in the stack. Returns (z, (dy, dx), scores)."""
    scores = np.empty(len(stack))
    shifts = []
    b = max_shift
    for k, ref in enumerate(stack):
        s = motion.Registrar(ref, max_shift, sigma).estimate(img)
        back = motion.shift_bilinear(img, s)
        scores[k] = np.corrcoef(ref[b:-b, b:-b].ravel(), back[b:-b, b:-b].ravel())[0, 1]
        shifts.append(s)
    k = int(np.argmax(scores))
    z = float(k)
    if 0 < k < len(stack) - 1:
        z += motion._parabola(scores[k - 1], scores[k], scores[k + 1])
    return z, shifts[k], scores
