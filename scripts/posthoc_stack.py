"""Added after the results were seen: is the depth error set by the reference stack?

Depth error did not shrink with more light (about 0.7 planes offline at every light
level), which points away from photon noise. The reference stack averaged 60 frames per
plane, two seconds, so each plane's image depends on which cells happened to fire in
those two seconds. This reruns the middle light level with 600 frames per plane.

    uv run python scripts/posthoc_stack.py
"""

from __future__ import annotations

import json
import multiprocessing as mp
from dataclasses import replace

import numpy as np

from livetrace import experiments as ex
from livetrace import motion, provenance, sim, volume

FRAMES = (60, 600)


def one(args) -> dict:
    frames, seed = args
    n_planes, sigma_z = 30, 2.5
    cfg = sim.SimConfig(n_frames=900, photons=1.0, seed=seed)
    rng = np.random.default_rng(seed)
    pop = sim.make_population(cfg, rng)
    z = volume.depths(pop, n_planes, rng)
    stack = volume.reference_stack(
        pop, z, replace(cfg, photons=2.0), n_planes, sigma_z, frames, rng
    )
    z0 = float(rng.uniform(5, n_planes - 6))
    rec = sim.render(volume.at_depth(pop, z, z0, sigma_z), cfg, rng)
    z_live, _, _ = volume.locate(stack, rec.movie[:30].mean(axis=0).astype(np.float32))
    mc = motion.correct_offline(rec.movie)
    z_off, _, _ = volume.locate(stack, mc.template)
    return {
        "frames_per_plane": frames,
        "seed": seed,
        "live_depth_error": abs(z_live - z0),
        "offline_depth_error": abs(z_off - z0),
    }


def main() -> None:
    jobs = [(f, s) for f in FRAMES for s in ex.SEEDS]
    with mp.get_context("spawn").Pool(3) as pool:
        rows = pool.map(one, jobs)
    table = {}
    for f in FRAMES:
        r = [x for x in rows if x["frames_per_plane"] == f]
        table[str(f)] = {
            "runs": len(r),
            "live_depth_error_median": float(np.median([x["live_depth_error"] for x in r])),
            "offline_depth_error_median": float(np.median([x["offline_depth_error"] for x in r])),
            "live_depth_error_mean": float(np.mean([x["live_depth_error"] for x in r])),
            "offline_depth_error_mean": float(np.mean([x["offline_depth_error"] for x in r])),
        }
    out = {
        "provenance": provenance.record({"photons": 1.0, "frames_per_plane": list(FRAMES)}),
        "by_frames_per_plane": table,
        "runs": rows,
    }
    (ex.RESULTS / "posthoc_stack.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
