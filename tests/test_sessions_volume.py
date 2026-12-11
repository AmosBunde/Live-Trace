import numpy as np
import pytest

from livetrace import experiments, motion, sessions, sim, volume


def test_large_motion_stays_inside_the_search_range():
    cfg = sim.SimConfig(height=96, width=96, n_cells=20, n_frames=1200, photons=4.0, seed=8)
    cfg = sim.SimConfig(**{**cfg.__dict__, "motion_sd": 4.0})
    shifts = sim.motion(cfg, np.random.default_rng(0))
    assert np.abs(shifts).max() == sim.MOTION_LIMIT  # the clip is reached at this size
    rec = sim.simulate(cfg)
    res = motion.correct_offline(rec.movie, max_shift=12)
    # No estimate sits on the edge of the window, where there is no sub-pixel step.
    assert np.abs(res.shifts).max() < 11.5
    assert motion.shift_error(res.shifts, rec.shifts) < 0.3


def _population(cfg, seed=4):
    pop = sim.make_population(cfg, np.random.default_rng(seed))
    pop.axes[:] = (6.5, 3.0)  # long cells, so that a wrong orientation shows
    return pop


@pytest.mark.parametrize("angle", [12.0, -20.0])
def test_later_session_is_a_rigid_rotation_of_the_footprints(angle):
    cfg = sim.SimConfig(height=96, width=96, n_cells=12, min_dist=14.0, seed=4)
    hc, wc = cfg.height + 2 * cfg.margin, cfg.width + 2 * cfg.margin
    pop = _population(cfg)
    shift = (2.0, -3.0)
    change = sim.SessionChange(shift=shift, angle_deg=angle, replaced=0.0)
    later = sim.later_session(pop, cfg, change, np.random.default_rng(1))
    assert np.array_equal(later.ids, pop.ids)
    before = sim.footprint_stack(pop, hc, wc)
    after = sim.footprint_stack(later, hc, wc)
    inside = slice(24, -24)  # away from the canvas edge, where a turned cell may be cut
    checked = 0
    for a, b in zip(before, after):
        back = sessions.warp(b, angle, shift)  # session B brought into A's frame
        if a[inside, inside].sum() < 0.99 * a.sum() or back.sum() < 0.9 * a.sum():
            continue
        cos = float((a * back).sum() / np.sqrt((a * a).sum() * (back * back).sum()))
        assert cos > 0.97
        checked += 1
    assert checked >= 5


def test_estimate_transform_recovers_a_known_rotation_and_shift():
    cfg = sim.SimConfig(height=128, width=128, n_cells=40, seed=6)
    hc, wc = cfg.height + 2 * cfg.margin, cfg.width + 2 * cfg.margin
    pop = sim.make_population(cfg, np.random.default_rng(6))
    change = sim.SessionChange(shift=(3.0, -2.0), angle_deg=2.0, replaced=0.0)
    later = sim.later_session(pop, cfg, change, np.random.default_rng(2))
    a = sim.footprint_stack(pop, hc, wc).sum(axis=0)
    b = sim.footprint_stack(later, hc, wc).sum(axis=0)
    angles = tuple(np.arange(-3.0, 3.01, 0.5))
    ang, s, _ = sessions.estimate_transform(a, b, 12, angles)
    assert ang == 2.0
    assert sessions.placement_error(a.shape, ang, s, 2.0, (3.0, -2.0)) < 0.3
    # Every cell that stayed is paired with itself.
    m = cfg.margin
    fa = sim.footprint_stack(pop, hc, wc)[:, m:-m, m:-m]
    fb = sim.footprint_stack(later, hc, wc)[:, m:-m, m:-m]
    whole = (fa.reshape(len(fa), -1).sum(axis=1) > 20) & (fb.reshape(len(fb), -1).sum(axis=1) > 20)
    ia, ib = sessions.match_cells(fa[whole], fb[whole], ang, s)
    assert len(ia) >= 0.9 * whole.sum() and np.array_equal(ia, ib)


def test_locate_finds_the_depth_and_shift_of_a_plane():
    cfg = sim.SimConfig(height=96, width=96, n_cells=25, n_frames=60, photons=4.0, seed=7)
    rng = np.random.default_rng(7)
    pop = sim.make_population(cfg, rng)
    z = volume.depths(pop, 12, rng)
    stack = volume.reference_stack(pop, z, cfg, 12, 2.5, 40, rng)
    assert stack.shape == (12, 96, 96)
    shifts = np.tile([2.0, -3.0], (cfg.n_frames, 1))
    rec = sim.render(volume.at_depth(pop, z, 5.4, 2.5), cfg, rng, shifts=shifts)
    depth, shift, scores = volume.locate(stack, rec.movie.mean(axis=0).astype(np.float32))
    assert abs(depth - 5.4) < 1.0
    assert np.abs(np.asarray(shift) - (2.0, -3.0)).max() < 0.5
    assert len(scores) == 12


def test_a_stored_result_is_reused_only_when_it_fits(tmp_path, monkeypatch):
    monkeypatch.setattr(experiments, "RESULTS", tmp_path)
    path = tmp_path / "x.json"
    config = {"a": 1, "shift": (1.0, 2.0)}
    assert experiments._cached(path, config) is None
    experiments._write(path, {"value": 3}, config)
    assert experiments._cached(path, config)["value"] == 3
    assert experiments._cached(path, {**config, "a": 2}) is None
    assert experiments._cached(path, config, force=True) is None
    assert experiments._cached(path, config, complete=lambda d: "targets" in d) is None


def test_asking_for_a_missing_step_fails(monkeypatch):
    import builtins

    real = builtins.__import__

    def without_rust(name, *args, **kwargs):
        if name == "livetrace_rs":
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_rust)
    with pytest.raises(RuntimeError, match="not installed"):
        experiments.require_backend("rust")
    assert experiments.require_backend("numpy") == "numpy"
    with pytest.raises(ValueError):
        experiments.require_backend("fortran")
