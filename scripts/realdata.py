"""Suite2p and this pipeline on one labeled Neurofinder recording.

The recording is neurofinder.00.00 (Svoboda Lab, GCaMP6s, 7 Hz, 512 x 512). The first
1,500 of its 3,024 frames are used, because of the disk and memory of the machine this
ran on. Both tools see the same frames. The labels are the 330 human-drawn regions that
come with the recording.

Scoring follows the Neurofinder challenge: a found cell matches a labeled one when
their centres are within 5 pixels, matched one to one.

    data/s2p-venv/bin/python scripts/realdata.py suite2p     # needs Suite2p
    uv run python scripts/realdata.py livetrace
    uv run python scripts/realdata.py score

Settings for both tools were fixed before either was scored against the labels.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "neurofinder"
SCRATCH = ROOT / "results" / "scratch"
FS = 7.0


def run_suite2p() -> None:
    import suite2p

    db = suite2p.default_db()
    db.update({"data_path": [str(DATA / "tif")], "save_path0": str(DATA / "s2p_out")})
    settings = suite2p.default_settings()
    settings.update({"torch_device": "cpu", "fs": FS, "tau": 1.25})
    settings["io"]["delete_bin"] = True
    settings["run"]["do_regmetrics"] = False
    t0 = time.perf_counter()
    suite2p.run_s2p(db=db, settings=settings)
    seconds = time.perf_counter() - t0
    plane = next((DATA / "s2p_out").rglob("stat.npy")).parent
    stat = np.load(plane / "stat.npy", allow_pickle=True)
    iscell = np.load(plane / "iscell.npy")
    rois = [
        {"centre": [float(np.mean(s["ypix"])), float(np.mean(s["xpix"]))], "cell": bool(c[0] > 0.5)}
        for s, c in zip(stat, iscell)
    ]
    SCRATCH.mkdir(parents=True, exist_ok=True)
    out = {"version": suite2p.version, "seconds": seconds, "rois": rois, "fs": FS, "tau": 1.25}
    (SCRATCH / "suite2p_rois.json").write_text(json.dumps(out))
    print(
        len(rois),
        "regions,",
        sum(r["cell"] for r in rois),
        "classified as cells,",
        round(seconds),
        "s",
    )


def run_livetrace() -> None:
    import tifffile

    from livetrace import motion, segment

    movie = tifffile.memmap(DATA / "tif" / "first1500.tif")
    t0 = time.perf_counter()
    # Register every frame, and keep only the corrected movie averaged three frames at a
    # time: the full corrected movie would not fit in this machine's memory.
    bin_frames = 3
    template = movie[:400].mean(axis=0, dtype=np.float64).astype(np.float32)
    shifts = np.zeros((len(movie), 2))
    for _ in range(2):
        reg = motion.Registrar(template, max_shift=20)
        acc = np.zeros(template.shape, dtype=np.float64)
        for k in range(len(movie)):
            shifts[k] = reg.estimate(movie[k])
            acc += motion.shift_bilinear(movie[k], shifts[k])
        template = (acc / len(movie)).astype(np.float32)
    n = len(movie) // bin_frames
    binned = np.zeros((n, *template.shape), dtype=np.float32)
    for k in range(n * bin_frames):
        binned[k // bin_frames] += motion.shift_cubic(movie[k], shifts[k]) / bin_frames
    cfg = segment.SegConfig(radius=6.0, bin=1, max_cells=600)
    det = segment.detect(binned, cfg)
    seconds = time.perf_counter() - t0
    SCRATCH.mkdir(parents=True, exist_ok=True)
    out = {
        "seconds": seconds,
        "rois": [{"centre": [float(y), float(x)], "cell": True} for y, x in det.comps.centroids()],
        "radius": 6.0,
        "bin_frames": bin_frames,
        "motion_sd": [float(v) for v in shifts.std(axis=0)],
    }
    (SCRATCH / "livetrace_rois.json").write_text(json.dumps(out))
    print(len(det.comps), "cells,", round(seconds), "s")


def _score(found: np.ndarray, truth: np.ndarray, radius: float = 5.0) -> dict:
    from scipy.optimize import linear_sum_assignment

    if len(found) == 0:
        return {"found": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    d = np.linalg.norm(found[:, None, :] - truth[None, :, :], axis=2)
    cost = np.where(d <= radius, d, 1e6)
    rows, cols = linear_sum_assignment(cost)
    hits = int((d[rows, cols] <= radius).sum())
    p, r = hits / len(found), hits / len(truth)
    return {
        "found": len(found),
        "matched": hits,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
    }


def score() -> None:
    from livetrace import provenance

    regions = json.loads((DATA / "regions.json").read_text())
    truth = np.array([np.mean(r["coordinates"], axis=0) for r in regions])
    s2p = json.loads((SCRATCH / "suite2p_rois.json").read_text())
    lt = json.loads((SCRATCH / "livetrace_rois.json").read_text())
    centres = lambda rois, only: np.array(
        [r["centre"] for r in rois if r["cell"] or not only]
    ).reshape(-1, 2)
    out = {
        "provenance": provenance.record(
            {"recording": "neurofinder.00.00", "frames_used": 1500, "match_radius_px": 5.0}
        ),
        "labeled_cells": len(truth),
        "suite2p": {
            "version": s2p["version"],
            "seconds": s2p["seconds"],
            "classified_as_cells": _score(centres(s2p["rois"], True), truth),
            "all_regions": _score(centres(s2p["rois"], False), truth),
        },
        "livetrace": {"seconds": lt["seconds"], "cells": _score(centres(lt["rois"], True), truth)},
    }
    (ROOT / "results" / "realdata.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("labeled_cells", "suite2p", "livetrace")}, indent=1))


if __name__ == "__main__":
    {"suite2p": run_suite2p, "livetrace": run_livetrace, "score": score}[sys.argv[1]]()
