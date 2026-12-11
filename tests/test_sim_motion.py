import numpy as np

from livetrace import motion, sim


def small(**kw):
    base = {"height": 96, "width": 96, "n_cells": 20, "n_frames": 300, "photons": 4.0, "seed": 3}
    base.update(kw)
    return sim.SimConfig(**base)


def test_simulation_is_reproducible():
    a, b = sim.simulate(small()), sim.simulate(small())
    assert np.array_equal(a.movie, b.movie)
    assert a.movie.dtype == np.uint16 and a.movie.shape == (300, 96, 96)


def test_no_motion_means_zero_shifts():
    rec = sim.simulate(small(motion_sd=0.0))
    assert np.all(rec.shifts == 0)


def test_brighter_light_means_more_counts():
    lo, hi = sim.simulate(small(photons=0.5)), sim.simulate(small(photons=4.0))
    assert hi.movie.mean() > 5 * lo.movie.mean()


def test_registrar_recovers_a_known_shift():
    rng = np.random.default_rng(0)
    img = np.zeros((64, 64), dtype=np.float32)
    for _ in range(15):
        y, x = rng.integers(8, 56, size=2)
        yy, xx = np.mgrid[0:64, 0:64]
        img += np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 8.0)
    moved = sim.fourier_shift(img, (2.3, -1.6))
    dy, dx = motion.Registrar(img, max_shift=6).estimate(moved)
    assert abs(dy - 2.3) < 0.1 and abs(dx + 1.6) < 0.1


def test_shift_functions_undo_the_shift():
    yy, xx = np.mgrid[0:64, 0:64]
    img = np.exp(-((yy - 30) ** 2 + (xx - 34) ** 2) / 30.0).astype(np.float32)
    moved = sim.fourier_shift(img, (1.5, -2.25)).astype(np.float32)
    for fn in (motion.shift_bilinear, motion.shift_cubic):
        back = fn(moved, (1.5, -2.25))
        assert np.abs(back - img)[8:-8, 8:-8].max() < 0.02


def test_offline_correction_tracks_true_motion():
    rec = sim.simulate(small(photons=4.0, motion_sd=2.0))
    res = motion.correct_offline(rec.movie, max_shift=12)
    assert motion.shift_error(res.shifts, rec.shifts) < 0.3
