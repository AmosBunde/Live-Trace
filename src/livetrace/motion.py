"""Motion correction: estimate each frame's shift against a template and undo it.

The estimate is the peak of the cross-correlation between the frame and the template,
both low-pass filtered, searched within ``max_shift`` and refined to a fraction of a
pixel with a parabola through the peak and its neighbors. Whitening the spectrum, as
plain phase correlation does, amplifies photon noise at the light levels used here, so
the correlation is left unwhitened.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft as sfft
from scipy import ndimage


def lowpass_kernel(shape: tuple[int, int], sigma: float) -> np.ndarray:
    """Gaussian low-pass in the half-spectrum layout of rfft2."""
    h, w = shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    return np.exp(-2.0 * (np.pi * sigma) ** 2 * (fy * fy + fx * fx)).astype(np.float32)


def _parabola(left: float, mid: float, right: float) -> float:
    denom = left - 2.0 * mid + right
    if denom >= 0:  # not a maximum
        return 0.0
    return float(np.clip(0.5 * (left - right) / denom, -0.5, 0.5))


def peak_shift(xc: np.ndarray, max_shift: int) -> tuple[float, float]:
    """Sub-pixel location of the cross-correlation peak within the search range."""
    h, w = xc.shape
    m = max_shift
    # Gather the window of lags -m..m on both axes (lags wrap around the array).
    rows = np.r_[h - m : h, 0 : m + 1]
    cols = np.r_[w - m : w, 0 : m + 1]
    win = xc[np.ix_(rows, cols)]
    iy, ix = np.unravel_index(int(np.argmax(win)), win.shape)
    dy, dx = float(iy - m), float(ix - m)
    if 0 < iy < 2 * m:
        dy += _parabola(win[iy - 1, ix], win[iy, ix], win[iy + 1, ix])
    if 0 < ix < 2 * m:
        dx += _parabola(win[iy, ix - 1], win[iy, ix], win[iy, ix + 1])
    return dy, dx


@dataclass
class Registrar:
    """Holds a template, ready to register frames against it."""

    template: np.ndarray
    max_shift: int = 12
    sigma: float = 1.5

    def __post_init__(self) -> None:
        t = np.asarray(self.template, dtype=np.float32)
        self.shape = t.shape
        self.kernel = lowpass_kernel(self.shape, self.sigma)
        # Filter both images once each: the product carries the kernel squared.
        self.tconj = np.conj(sfft.rfft2(t - t.mean())) * (self.kernel * self.kernel)

    def estimate(self, frame: np.ndarray) -> tuple[float, float]:
        """Shift of the frame relative to the template: frame(x) = template(x - shift)."""
        f = np.asarray(frame, dtype=np.float32)
        xc = sfft.irfft2(sfft.rfft2(f - f.mean()) * self.tconj, s=self.shape)
        return peak_shift(xc, self.max_shift)


def shift_bilinear(frame: np.ndarray, shift: tuple[float, float]) -> np.ndarray:
    """out(x) = frame(x + shift), bilinear, edges clamped. The fast path."""
    f = np.asarray(frame, dtype=np.float32)
    h, w = f.shape
    y = np.clip(np.arange(h, dtype=np.float32) + np.float32(shift[0]), 0, h - 1)
    x = np.clip(np.arange(w, dtype=np.float32) + np.float32(shift[1]), 0, w - 1)
    y0 = np.minimum(np.floor(y).astype(np.intp), h - 2)
    x0 = np.minimum(np.floor(x).astype(np.intp), w - 2)
    wy = (y - y0).astype(np.float32)[:, None]
    wx = (x - x0).astype(np.float32)[None, :]
    top = f[y0][:, x0] * (1 - wx) + f[y0][:, x0 + 1] * wx
    bot = f[y0 + 1][:, x0] * (1 - wx) + f[y0 + 1][:, x0 + 1] * wx
    return top * (1 - wy) + bot * wy


def shift_cubic(frame: np.ndarray, shift: tuple[float, float]) -> np.ndarray:
    """out(x) = frame(x + shift), cubic spline, edges clamped. The careful path."""
    return ndimage.shift(
        np.asarray(frame, dtype=np.float32), (-shift[0], -shift[1]), order=3, mode="nearest"
    )


@dataclass
class MotionResult:
    corrected: np.ndarray  # (T, H, W) float32
    shifts: np.ndarray  # (T, 2) estimated shift of each frame
    template: np.ndarray  # (H, W) float32


def correct_offline(
    movie: np.ndarray, max_shift: int = 12, n_iter: int = 3, sigma: float = 1.5
) -> MotionResult:
    """Register every frame, average, and repeat with the sharper average as template."""
    t = movie.shape[0]
    template = movie.mean(axis=0, dtype=np.float64).astype(np.float32)
    shifts = np.zeros((t, 2))
    for _ in range(n_iter):
        reg = Registrar(template, max_shift, sigma)
        acc = np.zeros(template.shape, dtype=np.float64)
        for k in range(t):
            shifts[k] = reg.estimate(movie[k])
            acc += shift_bilinear(movie[k], shifts[k])
        template = (acc / t).astype(np.float32)
    corrected = np.empty(movie.shape, dtype=np.float32)
    for k in range(t):
        corrected[k] = shift_cubic(movie[k], shifts[k])
    return MotionResult(corrected, shifts, corrected.mean(axis=0))


def shift_error(estimated: np.ndarray, true: np.ndarray) -> float:
    """Root-mean-square error in pixels. A constant offset is the template's own
    position, which is arbitrary, so it is removed first."""
    d = estimated - true
    d = d - d.mean(axis=0, keepdims=True)
    return float(np.sqrt((d**2).sum(axis=1).mean()))
