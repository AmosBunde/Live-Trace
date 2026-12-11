"""Added after the results were seen: where do the false detections sit?

Precision fell as motion grew (0.997, 0.87 and 0.67 at 0.5, 2 and 4 pixels). Motion
carries tissue from outside the field into the frame, so the question is whether the
extra detections sit at the border. For each run this recomputes the offline detection
and splits found cells by whether their centre is within ``BORDER`` pixels of an edge.

    uv run python scripts/posthoc_edge.py
"""

from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from livetrace import experiments as ex
from livetrace import metrics, motion, provenance, segment, sim

BORDER = 8


def one(args) -> dict:
    motion_sd, seed = args
    cfg = sim.SimConfig(photons=1.0, motion_sd=motion_sd, seed=seed)
    rec = sim.simulate(cfg)
    mc = motion.correct_offline(rec.movie)
    det = segment.detect(mc.corrected)
    seen = rec.visible > 0.02
    m = metrics.match_footprints(det.comps.dense(), rec.footprints[seen], rec.core[seen])
    cen = det.comps.centroids()
    edge = (
        (cen[:, 0] < BORDER)
        | (cen[:, 1] < BORDER)
        | (cen[:, 0] >= cfg.height - BORDER)
        | (cen[:, 1] >= cfg.width - BORDER)
    )
    hit = np.zeros(len(cen), dtype=bool)
    hit[m.found] = True
    return {
        "motion_sd": motion_sd,
        "seed": seed,
        "found": len(cen),
        "false": int((~hit).sum()),
        "false_at_border": int((~hit & edge).sum()),
        "false_inside": int((~hit & ~edge).sum()),
        "precision_all": float(hit.mean()),
        "precision_inside": float(hit[~edge].mean()) if (~edge).any() else None,
    }


def main() -> None:
    jobs = [(m, s) for m in ex.MOTION for s in ex.SEEDS]
    with mp.get_context("spawn").Pool(3) as pool:
        rows = pool.map(one, jobs)
    table = {}
    for m in ex.MOTION:
        r = [x for x in rows if x["motion_sd"] == m]
        table[str(m)] = {
            "runs": len(r),
            "false_detections": sum(x["false"] for x in r),
            "false_at_border": sum(x["false_at_border"] for x in r),
            "false_inside": sum(x["false_inside"] for x in r),
            "precision_all": float(np.mean([x["precision_all"] for x in r])),
            "precision_inside": float(np.mean([x["precision_inside"] for x in r])),
        }
    out = {
        "provenance": provenance.record({"border_px": BORDER, "photons": 1.0}),
        "by_motion": table,
        "runs": rows,
    }
    Path(ex.RESULTS / "posthoc_edge.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
