"""The runs behind the report. Every function returns plain data and writes one JSON
file with a record of how it was produced."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from . import metrics, motion, provenance, realtime, segment, sessions, sim, volume

RESULTS = provenance.ROOT / "results"
SEEDS = (10, 11, 12, 13, 14)
LIGHT = (0.25, 0.5, 1.0, 2.0, 4.0)
MOTION = (0.5, 2.0, 4.0)
INIT = 600  # frames: a 20-second start at 30 Hz
ANGLES = tuple(np.round(np.arange(-3.0, 3.01, 0.25), 2).tolist())


def require_backend(name: str) -> str:
    """Check that the per-frame step asked for can run. The experiments never fall back
    from one step to the other: a result must say which step produced it."""
    if name not in ("rust", "numpy"):
        raise ValueError(f"unknown backend {name!r}")
    if name == "rust":
        try:
            import livetrace_rs  # noqa: F401
        except ImportError as err:
            raise RuntimeError(
                "The Rust step (livetrace_rs) is not installed. Install it with "
                "`uv sync --extra dev --extra rust`, or ask for the NumPy step on purpose "
                "with backend='numpy' (--backend numpy on the command line)."
            ) from err
    return name


def _plain(config: dict) -> dict:
    """A configuration as it reads back from a result file."""
    return json.loads(json.dumps(config, default=float))


def _cached(path: Path, config: dict | None, force: bool = False, complete=None) -> dict | None:
    """A stored result, if it can stand in for a new run: it was made with the same
    configuration and holds everything this call asks for. The code version is not
    compared; after changing the code, rerun with ``force``."""
    if force or not path.exists():
        return None
    data = json.loads(path.read_text())
    if config is not None and data.get("provenance", {}).get("config") != _plain(config):
        return None
    if complete is not None and not complete(data):
        return None
    return data


def _write(path: Path, data: dict, config: dict) -> dict:
    data = {"provenance": provenance.record(config), **data}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, default=float))
    return data


def _truth(rec: sim.Recording):
    seen = rec.visible > 0.02
    return seen, rec.footprints[seen], rec.core[seen], rec.traces[seen], rec.ids[seen]


def _clean(values) -> list:
    return [None if not np.isfinite(v) else round(float(v), 5) for v in values]


# -- one recording, offline and streamed ----------------------------------------------


def condition(
    photons: float,
    motion_sd: float,
    seed: int,
    stim: bool = False,
    backend: str = "rust",
    force: bool = False,
) -> dict:
    require_backend(backend)
    path = RESULTS / "runs" / f"cond_p{photons}_m{motion_sd}_s{seed}.json"
    cfg = sim.SimConfig(photons=photons, motion_sd=motion_sd, seed=seed)
    stored = _cached(
        path,
        asdict(cfg),
        force,
        lambda d: d["stream"]["backend"] == backend and (not stim or "targets" in d),
    )
    if stored is not None:
        return stored
    rec = sim.simulate(cfg)
    seen, truth, core, true_traces, _ = _truth(rec)
    overlap = metrics.overlap_fraction(rec.footprints)[seen]
    out: dict = {"photons": photons, "motion_sd": motion_sd, "seed": seed}
    out["n_true_core"] = int(core.sum())

    # Offline: the whole recording at once.
    t0 = time.perf_counter()
    mc = motion.correct_offline(rec.movie)
    det = segment.detect(mc.corrected)
    c_off, _ = segment.extract(mc.corrected, det.comps)
    seconds = time.perf_counter() - t0
    roi = segment.roi_mean(mc.corrected, det.comps)
    m_off = metrics.match_footprints(det.comps.dense(), truth, core)
    corr_fact = metrics.pearson_rows(c_off[m_off.found], true_traces[m_off.truth])
    corr_roi = metrics.pearson_rows(roi[m_off.found], true_traces[m_off.truth])
    out["offline"] = {
        "shift_error": motion.shift_error(mc.shifts, rec.shifts),
        "shift_error_after_start": motion.shift_error(mc.shifts[INIT:], rec.shifts[INIT:]),
        "precision": m_off.precision,
        "recall": m_off.recall,
        "f1": m_off.f1,
        "n_found": len(det.comps),
        "trace_corr_median": float(np.nanmedian(corr_fact)) if len(corr_fact) else None,
        "trace_snr_median": float(np.nanmedian([metrics.trace_snr(c_off[k]) for k in m_off.found]))
        if len(m_off.found)
        else None,
        "seconds": seconds,
    }
    out["cells"] = {
        "overlap": _clean(overlap[m_off.truth]),
        "corr_factorized": _clean(corr_fact),
        "corr_roi_mean": _clean(corr_roi),
    }

    # Streamed: a 20-second start, then one frame at a time.
    stream = realtime.Stream(rec.movie[:INIT], backend=backend, threads=2)
    m_start = metrics.match_footprints(stream.comps.dense(), truth, core)
    n_start = len(stream.comps)
    rt = stream.run(rec.movie[INIT:])
    stream.close()
    m_end = metrics.match_footprints(stream.comps.dense(), truth, core)
    corr_rt = metrics.pearson_rows(rt[m_end.found], true_traces[m_end.truth][:, INIT:])
    off_by_truth = dict(zip(m_off.truth.tolist(), m_off.found.tolist()))
    pairs = [
        (k_rt, off_by_truth[t]) for k_rt, t in zip(m_end.found, m_end.truth) if t in off_by_truth
    ]
    agree = (
        metrics.pearson_rows(
            np.stack([rt[a] for a, _ in pairs]), np.stack([c_off[b, INIT:] for _, b in pairs])
        )
        if pairs
        else np.array([])
    )
    lat = np.asarray(stream.latencies) * 1e3
    out["stream"] = {
        "backend": backend,
        "shift_error": motion.shift_error(np.asarray(stream.shifts), rec.shifts[INIT:]),
        "start_precision": m_start.precision,
        "start_recall": m_start.recall,
        "start_f1": m_start.f1,
        "n_at_start": n_start,
        "end_precision": m_end.precision,
        "end_recall": m_end.recall,
        "end_f1": m_end.f1,
        "n_at_end": len(stream.comps),
        "trace_corr_median": float(np.nanmedian(corr_rt)) if len(corr_rt) else None,
        "agreement_median": float(np.nanmedian(agree)) if len(agree) else None,
        "agreement": _clean(agree),
        "n_in_both": len(pairs),
        "start_seconds": stream.init_seconds,
        "latency_ms_median": float(np.median(lat)),
        "latency_ms_p95": float(np.percentile(lat, 95)),
        "latency_ms_max": float(lat.max()),
    }

    # How much data is needed before cells can be targeted.
    if stim:
        rows = []
        for n in (150, 300, 600, 1200):
            t0 = time.perf_counter()
            _mc0, det0 = realtime.prepare(rec.movie[:n])
            secs = time.perf_counter() - t0
            m0 = metrics.match_footprints(det0.comps.dense(), truth, core)
            rows.append(
                {
                    "frames": n,
                    "seconds_of_data": n / cfg.fps,
                    "precision": m0.precision,
                    "recall": m0.recall,
                    "n_found": len(det0.comps),
                    "compute_seconds": secs,
                }
            )
        out["targets"] = rows
    return _write(path, out, asdict(cfg))


def condition_grid() -> list[tuple[float, float, int, bool]]:
    grid = [(p, 2.0, s, p == 1.0) for p in LIGHT for s in SEEDS]
    grid += [(1.0, m, s, False) for m in MOTION if m != 2.0 for s in SEEDS]
    return grid


# -- the same cells across two sessions --------------------------------------------------


def session_pair(angle: float, seed: int, force: bool = False) -> dict:
    path = RESULTS / "runs" / f"sess_a{angle}_s{seed}.json"
    cfg = sim.SimConfig(n_frames=1800, photons=1.0, seed=seed)
    replaced = 0.2

    def same_setup(d: dict) -> bool:
        # The stored configuration also holds the session shift, which is only drawn
        # further down, so the comparison is on everything else.
        had = d.get("provenance", {}).get("config", {})
        change = had.get("change", {})
        return (
            had.get("sim") == _plain(asdict(cfg))
            and change.get("angle_deg") == angle
            and change.get("replaced") == replaced
        )

    stored = _cached(path, None, force, same_setup)
    if stored is not None:
        return stored
    rng = np.random.default_rng(seed)
    pop_a = sim.make_population(cfg, rng)
    rec_a = sim.render(pop_a, cfg, rng)
    shift = rng.uniform(-8, 8, size=2)
    change = sim.SessionChange(shift=tuple(shift), angle_deg=angle, replaced=replaced)
    rec_b = sim.render(sim.later_session(pop_a, cfg, change, rng), cfg, rng)
    ms = 20  # search range: the session shift plus motion

    mc_a, mc_b = motion.correct_offline(rec_a.movie), motion.correct_offline(rec_b.movie)
    det_a, det_b = segment.detect(mc_a.corrected), segment.detect(mc_b.corrected)
    # Where each template sits relative to its scene.
    o_a = (rec_a.shifts - mc_a.shifts).mean(axis=0)
    o_b = (rec_b.shifts - mc_b.shifts).mean(axis=0)
    rot = sessions._rot(angle)
    true_shift = shift + o_b - rot @ o_a

    _, truth_a, core_a, _, ids_a = _truth(rec_a)
    _, truth_b, core_b, _, ids_b = _truth(rec_b)
    m_a = metrics.match_footprints(det_a.comps.dense(), truth_a, core_a)
    m_b = metrics.match_footprints(det_b.comps.dense(), truth_b, core_b)
    id_a = dict(zip(m_a.found.tolist(), ids_a[m_a.truth].tolist()))
    id_b = dict(zip(m_b.found.tolist(), ids_b[m_b.truth].tolist()))
    common = set(ids_a[core_a].tolist()) & set(ids_b[core_b].tolist())

    def score(pairs_a, pairs_b, ident_a, ident_b) -> dict:
        right = sum(
            1
            for a, b in zip(pairs_a.tolist(), pairs_b.tolist())
            if a in ident_a and b in ident_b and ident_a[a] == ident_b[b] and ident_a[a] in common
        )
        prec = right / len(pairs_a) if len(pairs_a) else 0.0
        rec = right / len(common) if common else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        return {"precision": prec, "recall": rec, "f1": f1, "pairs": len(pairs_a)}

    out: dict = {"angle": angle, "seed": seed, "n_common": len(common)}
    fa, fb = det_a.comps.dense(), det_b.comps.dense()
    for name, angles in (("with_rotation", ANGLES), ("ignoring_rotation", (0.0,))):
        ang, s, _sc = sessions.estimate_transform(mc_a.template, mc_b.template, ms, angles)
        ia, ib = sessions.match_cells(fa, fb, ang, s)
        out[name] = {
            "angle": ang,
            "placement_error": sessions.placement_error(
                mc_a.template.shape, ang, s, angle, true_shift
            ),
            "found_cells": score(ia, ib, id_a, id_b),
        }
        # The matcher alone, given the true footprints of both sessions.
        ta, tb = sessions.match_cells(truth_a, truth_b, ang, s)
        out[name]["true_footprints"] = score(
            ta, tb, dict(enumerate(ids_a.tolist())), dict(enumerate(ids_b.tolist()))
        )

    # Live: place the field from the first frames of the new session.
    live = []
    for n in (30, 150):
        img = rec_b.movie[:n].mean(axis=0).astype(np.float32)
        t0 = time.perf_counter()
        ang, s, _ = sessions.estimate_transform(mc_a.template, img, ms, ANGLES)
        ms_taken = (time.perf_counter() - t0) * 1e3
        true_live = shift + rec_b.shifts[:n].mean(axis=0) - rot @ o_a
        live.append(
            {
                "frames": n,
                "placement_error": sessions.placement_error(img.shape, ang, s, angle, true_live),
                "compute_ms": ms_taken,
            }
        )
    out["live"] = live
    return _write(path, out, {"sim": asdict(cfg), "change": asdict(change)})


# -- one plane in a reference volume ----------------------------------------------------


def volume_case(photons: float, seed: int, force: bool = False) -> dict:
    path = RESULTS / "runs" / f"vol_p{photons}_s{seed}.json"
    n_planes, sigma_z = 30, 2.5
    cfg = sim.SimConfig(n_frames=900, photons=photons, seed=seed)
    config = {"sim": asdict(cfg), "planes": n_planes, "sigma_z": sigma_z}
    stored = _cached(path, config, force)
    if stored is not None:
        return stored
    rng = np.random.default_rng(seed)
    pop = sim.make_population(cfg, rng)
    z = volume.depths(pop, n_planes, rng)
    stack = volume.reference_stack(pop, z, replace(cfg, photons=2.0), n_planes, sigma_z, 60, rng)
    z0 = float(rng.uniform(5, n_planes - 6))
    rec = sim.render(volume.at_depth(pop, z, z0, sigma_z), cfg, rng)

    img = rec.movie[:30].mean(axis=0).astype(np.float32)
    z_live, s_live, _ = volume.locate(stack, img)
    true_live = rec.shifts[:30].mean(axis=0)
    mc = motion.correct_offline(rec.movie)
    z_off, s_off, _ = volume.locate(stack, mc.template)
    true_off = (rec.shifts - mc.shifts).mean(axis=0)
    out = {
        "photons": photons,
        "seed": seed,
        "true_depth": z0,
        "live": {
            "depth_error": abs(z_live - z0),
            "xy_error": float(np.linalg.norm(np.asarray(s_live) - true_live)),
        },
        "offline": {
            "depth_error": abs(z_off - z0),
            "xy_error": float(np.linalg.norm(np.asarray(s_off) - true_off)),
        },
    }
    return _write(path, out, config)


# -- what one frame costs ------------------------------------------------------------------


def latency(
    size: int = 512,
    n_cells: int = 300,
    frames: int = 1500,
    seed: int = 20,
    name: str = "latency",
    backend: str = "rust",
) -> dict:
    """Time the per-frame step. ``frames`` is how many are streamed after the start; the
    rows that look for new cells need enough of them for searches to run and be merged,
    and the run fails if none did."""
    require_backend(backend)
    cfg = sim.SimConfig(
        height=size, width=size, n_cells=n_cells, n_frames=INIT + frames, photons=1.0, seed=seed
    )
    rec = sim.simulate(cfg)
    prepared = realtime.prepare(rec.movie[:INIT])
    variants = [("numpy", 1, False), ("numpy", 4, False)]
    if backend == "rust":
        variants += [("rust", t, False) for t in (1, 2, 4, 8)]
        variants += [("numpy", 4, True), ("rust", 4, True)]
    else:
        variants += [("numpy", 4, True)]
    rows = []
    for step, threads, search in variants:
        stream = realtime.Stream(
            rec.movie[:INIT],
            backend=step,
            threads=threads,
            find_new_cells=search,
            prepared=prepared,
        )
        stream.run(rec.movie[INIT:])
        stream.close()
        if search and stream.merges == 0:
            raise RuntimeError(
                f"{frames} frames were too few for a search for new cells to run and be "
                "merged, so these rows would not measure it. Stream more frames."
            )
        ms = np.asarray(stream.latencies) * 1e3
        lat = ms[10:]  # the first ten frames warm caches
        row = {
            "step": step,
            "threads": threads,
            "looks_for_new_cells": search,
            "cells_at_start": len(prepared[1].comps),
            "cells_at_end": len(stream.comps),
            "searches": stream.searches,
            "merges": stream.merges,
            "cells_added": stream.cells_added,
            "median_ms": float(np.median(lat)),
            "p95_ms": float(np.percentile(lat, 95)),
            "p99_ms": float(np.percentile(lat, 99)),
            "worst_ms": float(lat.max()),
            "frames": len(lat),
        }
        if search:
            # Where the slow frames sit: the frame that hands a search to the worker
            # thread, the frames before its result is due, the frame that merges the
            # result (the loop waits there if the search is still running), and the rest.
            kind = np.asarray(stream.frame_kinds[10:])
            for label in ("submit", "searching", "merge", "idle"):
                part = lat[kind == label]
                row[f"{label}_frames"] = len(part)
                row[f"{label}_median_ms"] = float(np.median(part)) if len(part) else None
                row[f"{label}_worst_ms"] = float(part.max()) if len(part) else None
        rows.append(row)
    out = {"frame": [size, size], "cells_simulated": n_cells, "rows": rows}
    return _write(RESULTS / f"{name}.json", out, asdict(cfg))
