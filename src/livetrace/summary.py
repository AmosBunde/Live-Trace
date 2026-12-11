"""Collect every run into one file and score the predictions of PLAN.md."""

from __future__ import annotations

import json

import numpy as np

from . import experiments as ex
from . import provenance
from .metrics import bootstrap_ci


def _load(prefix: str) -> list[dict]:
    return [
        json.loads(p.read_text()) for p in sorted((ex.RESULTS / "runs").glob(f"{prefix}_*.json"))
    ]


def _ci(values) -> dict:
    mean, lo, hi = bootstrap_ci(values)
    n = len([v for v in values if v is not None])
    return {"mean": round(mean, 4), "low": round(lo, 4), "high": round(hi, 4), "n": n}


def _verdict(clauses: dict) -> str:
    vals = [v for v in clauses.values() if v is not None]
    if not vals:
        return "not scored"
    if all(vals):
        return "supported"
    return "mixed" if any(vals) else "not supported"


def build() -> dict:
    cond = _load("cond")
    out: dict = {"provenance": provenance.record(), "runs": {"conditions": len(cond)}}

    def pick(photons=None, motion=None):
        return [
            r
            for r in cond
            if (photons is None or r["photons"] == photons)
            and (motion is None or r["motion_sd"] == motion)
        ]

    def row(runs: list[dict]) -> dict:
        g = lambda a, b: [r[a][b] for r in runs]
        return {
            "runs": len(runs),
            "offline_shift_error": _ci(g("offline", "shift_error")),
            "stream_shift_error": _ci(g("stream", "shift_error")),
            "offline_precision": _ci(g("offline", "precision")),
            "offline_recall": _ci(g("offline", "recall")),
            "offline_f1": _ci(g("offline", "f1")),
            "stream_start_recall": _ci(g("stream", "start_recall")),
            "stream_start_precision": _ci(g("stream", "start_precision")),
            "stream_end_recall": _ci(g("stream", "end_recall")),
            "stream_end_precision": _ci(g("stream", "end_precision")),
            "agreement": _ci(g("stream", "agreement_median")),
            "offline_trace_corr": _ci(g("offline", "trace_corr_median")),
            "stream_trace_corr": _ci(g("stream", "trace_corr_median")),
            "offline_trace_snr": _ci(g("offline", "trace_snr_median")),
            "offline_seconds": _ci(g("offline", "seconds")),
        }

    out["by_light"] = {str(p): row(pick(p, 2.0)) for p in ex.LIGHT if pick(p, 2.0)}
    out["by_motion"] = {str(m): row(pick(1.0, m)) for m in ex.MOTION if pick(1.0, m)}
    pred: dict = {}

    mid, low = out["by_light"].get("1.0"), out["by_light"].get("0.25")
    if mid and low:
        ratio = low["stream_shift_error"]["mean"] / low["offline_shift_error"]["mean"]
        c = {
            "offline_at_most_0.15_px_at_middle_light": mid["offline_shift_error"]["mean"] <= 0.15,
            "stream_at_most_0.30_px_at_middle_light": mid["stream_shift_error"]["mean"] <= 0.30,
            "stream_more_than_twice_offline_at_lowest_light": ratio > 2.0,
        }
        pred["1_motion_error"] = {
            "verdict": _verdict(c),
            "clauses": c,
            "stream_over_offline_at_lowest_light": round(ratio, 3),
        }
        c = {
            "offline_f1_at_least_0.85_at_middle_light": mid["offline_f1"]["mean"] >= 0.85,
            "offline_f1_at_most_0.60_at_lowest_light": low["offline_f1"]["mean"] <= 0.60,
        }
        pred["3_detection"] = {"verdict": _verdict(c), "clauses": c}
        gap = mid["offline_recall"]["mean"] - mid["stream_start_recall"]["mean"]
        c = {
            "agreement_at_least_0.90": mid["agreement"]["mean"] >= 0.90,
            "stream_recall_at_least_10_points_lower_after_the_start": gap >= 0.10,
        }
        pred["5_stream_against_offline"] = {
            "verdict": _verdict(c),
            "clauses": c,
            "recall_gap": round(gap, 4),
        }

    small, big = out["by_motion"].get("0.5"), out["by_motion"].get("4.0")
    if small and big:
        change = abs(big["offline_shift_error"]["mean"] - small["offline_shift_error"]["mean"])
        change /= small["offline_shift_error"]["mean"]
        c = {"changes_by_less_than_25_percent": change < 0.25}
        pred["2_motion_size"] = {"verdict": _verdict(c), "clauses": c, "change": round(change, 4)}

    # Prediction 4: separation helps only where cells overlap. All runs pooled.
    def gains(runs):
        ov, gain = [], []
        for r in runs:
            for o, a, b in zip(
                r["cells"]["overlap"], r["cells"]["corr_factorized"], r["cells"]["corr_roi_mean"]
            ):
                if o is not None and a is not None and b is not None:
                    ov.append(o)
                    gain.append(a - b)
        return np.asarray(ov), np.asarray(gain)

    if cond:
        ov, gain = gains(cond)
        over, lone = gain[ov > 0.20], gain[ov < 0.05]
        c = {
            "gain_at_least_0.10_where_overlap_above_20_percent": bool(
                len(over) and over.mean() >= 0.10
            ),
            "gain_below_0.02_where_overlap_below_5_percent": bool(len(lone) and lone.mean() < 0.02),
        }
        per_light = {}
        for p in ex.LIGHT:
            o2, g2 = gains(pick(p, None))
            per_light[str(p)] = {
                "overlapping": _ci(g2[o2 > 0.20]),
                "between": _ci(g2[(o2 >= 0.05) & (o2 <= 0.20)]),
                "alone": _ci(g2[o2 < 0.05]),
            }
        pred["4_separating_overlapping_cells"] = {
            "verdict": _verdict(c),
            "clauses": c,
            "gain_overlapping": _ci(over),
            "gain_between": _ci(gain[(ov >= 0.05) & (ov <= 0.20)]),
            "gain_alone": _ci(lone),
            "by_light": per_light,
        }

    # Prediction 7: cells found fast enough to target.
    tg = [r["targets"] for r in cond if "targets" in r]
    if tg:
        table = {}
        for k, n in enumerate((150, 300, 600, 1200)):
            table[str(n)] = {
                "seconds_of_data": n / 30.0,
                "precision": _ci([t[k]["precision"] for t in tg]),
                "recall": _ci([t[k]["recall"] for t in tg]),
                "compute_seconds": _ci([t[k]["compute_seconds"] for t in tg]),
            }
        c = {
            "half_the_cells_from_10_seconds": table["300"]["recall"]["mean"] >= 0.5,
            "precision_at_least_0.90_from_10_seconds": table["300"]["precision"]["mean"] >= 0.90,
            "80_percent_from_40_seconds": table["1200"]["recall"]["mean"] >= 0.80,
        }
        pred["7_targets"] = {"verdict": _verdict(c), "clauses": c, "table": table}
        out["targets"] = table

    # Prediction 6: latency.
    lat_path = ex.RESULTS / "latency.json"
    if lat_path.exists():
        lat = json.loads(lat_path.read_text())
        out["latency"] = lat["rows"]
        out["latency_provenance"] = lat["provenance"]

        def find(step, threads, search=False):
            for r in lat["rows"]:
                if (r["step"], r["threads"], r["looks_for_new_cells"]) == (step, threads, search):
                    return r
            return None

        ref = find("numpy", 1)
        rust = [r for r in lat["rows"] if r["step"] == "rust" and not r["looks_for_new_cells"]]
        if ref and rust:
            best = min(rust, key=lambda r: r["median_ms"])
            r4, r8 = find("rust", 4), find("rust", 8)
            c = {
                "numpy_p95_under_33_ms": ref["p95_ms"] < 33.0,
                "rust_at_least_3_times_faster_at_the_median": ref["median_ms"] / best["median_ms"]
                >= 3.0,
                "rust_p95_under_10_ms": best["p95_ms"] < 10.0,
                "eight_threads_gain_less_than_1.3_over_four": (
                    r4["median_ms"] / r8["median_ms"] < 1.3 if r4 and r8 else None
                ),
            }
            pred["6_latency"] = {
                "verdict": _verdict(c),
                "clauses": c,
                "speedup_at_median": round(ref["median_ms"] / best["median_ms"], 2),
                "best_rust_threads": best["threads"],
                "four_to_eight_threads": round(r4["median_ms"] / r8["median_ms"], 2)
                if r4 and r8
                else None,
            }

    # Prediction 8: the same cells across sessions.
    sess = _load("sess")
    if sess:
        out["runs"]["sessions"] = len(sess)

        def srow(runs):
            return {
                "runs": len(runs),
                "f1_with_rotation": _ci([r["with_rotation"]["found_cells"]["f1"] for r in runs]),
                "f1_ignoring_rotation": _ci(
                    [r["ignoring_rotation"]["found_cells"]["f1"] for r in runs]
                ),
                "f1_true_footprints_with_rotation": _ci(
                    [r["with_rotation"]["true_footprints"]["f1"] for r in runs]
                ),
                "f1_true_footprints_ignoring_rotation": _ci(
                    [r["ignoring_rotation"]["true_footprints"]["f1"] for r in runs]
                ),
                "placement_error_offline": _ci(
                    [r["with_rotation"]["placement_error"] for r in runs]
                ),
                "placement_error_live_1s": _ci([r["live"][0]["placement_error"] for r in runs]),
                "placement_error_live_5s": _ci([r["live"][1]["placement_error"] for r in runs]),
                "live_compute_ms": _ci([r["live"][0]["compute_ms"] for r in runs]),
            }

        table = {str(a): srow([r for r in sess if r["angle"] == a]) for a in (0.0, 1.0, 2.0)}
        table["all"] = srow(sess)
        out["sessions"] = table
        c = {
            "offline_f1_at_least_0.90": table["all"]["f1_with_rotation"]["mean"] >= 0.90,
            "below_0.80_at_2_degrees_when_rotation_is_ignored": table["2.0"][
                "f1_ignoring_rotation"
            ]["mean"]
            < 0.80,
            "live_within_0.5_px_from_one_second": table["all"]["placement_error_live_1s"]["mean"]
            <= 0.5,
        }
        pred["8_sessions"] = {"verdict": _verdict(c), "clauses": c}

    # Prediction 9: a plane in a reference volume.
    vol = _load("vol")
    if vol:
        out["runs"]["volume"] = len(vol)
        table = {}
        for p in (0.25, 1.0, 4.0):
            runs = [r for r in vol if r["photons"] == p]
            if not runs:
                continue
            table[str(p)] = {
                "runs": len(runs),
                "live_depth_error_median": float(
                    np.median([r["live"]["depth_error"] for r in runs])
                ),
                "offline_depth_error_median": float(
                    np.median([r["offline"]["depth_error"] for r in runs])
                ),
                "live_depth_error": _ci([r["live"]["depth_error"] for r in runs]),
                "offline_depth_error": _ci([r["offline"]["depth_error"] for r in runs]),
                "live_xy_error": _ci([r["live"]["xy_error"] for r in runs]),
                "offline_xy_error": _ci([r["offline"]["xy_error"] for r in runs]),
            }
        out["volume"] = table
        if "1.0" in table:
            c = {
                "live_within_one_plane": table["1.0"]["live_depth_error_median"] <= 1.0,
                "offline_within_half_a_plane": table["1.0"]["offline_depth_error_median"] <= 0.5,
            }
            pred["9_volume"] = {"verdict": _verdict(c), "clauses": c}

    rep_path = ex.RESULTS / "latency_repeat.json"
    if rep_path.exists():
        out["latency_repeat"] = json.loads(rep_path.read_text())["rows"]
    edge_path = ex.RESULTS / "posthoc_edge.json"
    if edge_path.exists():
        out["posthoc_border"] = json.loads(edge_path.read_text())["by_motion"]

    stack_path = ex.RESULTS / "posthoc_stack.json"
    if stack_path.exists():
        out["posthoc_stack"] = json.loads(stack_path.read_text())["by_frames_per_plane"]
    cond = _load("cond")
    if cond:
        out["stream_latency_all_runs"] = {
            "runs": len(cond),
            "median_of_run_medians_ms": float(
                np.median([r["stream"]["latency_ms_median"] for r in cond])
            ),
            "worst_frame_ms": float(max(r["stream"]["latency_ms_max"] for r in cond)),
            "runs_with_a_frame_over_33_ms": sum(r["stream"]["latency_ms_max"] > 33.0 for r in cond),
        }

    # Prediction 10: against Suite2p on a labeled recording.
    real_path = ex.RESULTS / "realdata.json"
    if real_path.exists():
        real = json.loads(real_path.read_text())
        s2p = real["suite2p"]["classified_as_cells"]
        mine = real["livetrace"]["cells"]
        c = {
            "suite2p_higher_by_at_least_0.10": s2p["f1"] - mine["f1"] >= 0.10,
            "both_below_0.70": s2p["f1"] < 0.70 and mine["f1"] < 0.70,
        }
        pred["10_suite2p_on_real_data"] = {
            "verdict": _verdict(c),
            "clauses": c,
            "f1_difference": round(s2p["f1"] - mine["f1"], 4),
        }
        out["realdata"] = {k: real[k] for k in ("labeled_cells", "suite2p", "livetrace")}
    else:
        pred["10_suite2p_on_real_data"] = {"verdict": "not scored", "clauses": {}}
    # Which code wrote the runs. Result files are reused when they exist, so one summary
    # can rest on runs from several commits; this makes that visible.
    commits: dict[str, dict] = {}
    for p in sorted((ex.RESULTS / "runs").glob("*.json")):
        prov = json.loads(p.read_text())["provenance"]
        entry = commits.setdefault(prov["commit"][:7], {"runs": 0, "with_uncommitted_changes": 0})
        entry["runs"] += 1
        entry["with_uncommitted_changes"] += bool(prov["uncommitted_changes"])
    out["run_commits"] = commits

    out["predictions"] = pred
    (ex.RESULTS / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    return out
