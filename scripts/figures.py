"""Draw the figures in the README from results/summary.json and one example recording.

uv run python scripts/figures.py            # charts from the result files
uv run python scripts/figures.py --example  # also the example recording (about two minutes)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "docs" / "img"
INK, OFF, LIVE, GREY = "#1f2e43", "#1f6f8b", "#ba3d1a", "#8a94a6"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def _series(table: dict, key: str):
    xs = sorted(table, key=float)
    m = np.array([table[x][key]["mean"] for x in xs])
    lo = np.array([table[x][key]["low"] for x in xs])
    hi = np.array([table[x][key]["high"] for x in xs])
    return np.array([float(x) for x in xs]), m, lo, hi


def _line(ax, table, key, color, label):
    x, m, lo, hi = _series(table, key)
    ax.plot(x, m, "-o", color=color, label=label, ms=4)
    ax.fill_between(x, lo, hi, color=color, alpha=0.15, lw=0)


def accuracy(s: dict) -> None:
    t = s["by_light"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    ax = axes[0]
    _line(ax, t, "offline_shift_error", OFF, "offline")
    _line(ax, t, "stream_shift_error", LIVE, "real time")
    ax.set(title="Motion error", ylabel="pixels (RMS)", xscale="log")
    ax = axes[1]
    _line(ax, t, "offline_recall", OFF, "offline, whole recording")
    _line(ax, t, "stream_start_recall", LIVE, "real time, after a 20 s start")
    _line(ax, t, "stream_end_recall", GREY, "real time, at the end")
    ax.set(title="Cells found (recall)", ylim=(0, 1.02), xscale="log")
    ax = axes[2]
    _line(ax, t, "offline_precision", OFF, "offline")
    _line(ax, t, "stream_end_precision", GREY, "real time, at the end")
    ax.set(title="Found cells that are real (precision)", ylim=(0, 1.02), xscale="log")
    for ax in axes:
        ax.set_xlabel("photons per pixel per frame")
        ax.set_xticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
        ax.minorticks_off()
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(IMG / "accuracy_by_light.png", dpi=160)
    plt.close(fig)


def agreement(s: dict) -> None:
    t = s["by_light"]
    fig, ax = plt.subplots(figsize=(5, 3.3))
    _line(ax, t, "agreement", INK, "real time against offline")
    _line(ax, t, "offline_trace_corr", OFF, "offline against truth")
    _line(ax, t, "stream_trace_corr", LIVE, "real time against truth")
    ax.set(
        title="Trace correlation",
        xlabel="photons per pixel per frame",
        xscale="log",
        ylim=(0, 1.02),
    )
    ax.set_xticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
    ax.minorticks_off()
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(IMG / "trace_agreement.png", dpi=160)
    plt.close(fig)


def latency(s: dict) -> None:
    rows = [r for r in s["latency"] if not r["looks_for_new_cells"]]
    labels = [f"{'NumPy' if r['step'] == 'numpy' else 'Rust'}\n{r['threads']} thr" for r in rows]
    fig, ax = plt.subplots(figsize=(6.5, 3.3))
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [r["median_ms"] for r in rows], 0.4, color=OFF, label="median")
    ax.bar(x + 0.2, [r["p95_ms"] for r in rows], 0.4, color=LIVE, label="95th percentile")
    ax.axhline(33.3, color=GREY, ls="--", lw=1)
    ax.text(len(rows) - 0.5, 34, "30 Hz budget", ha="right", color=GREY, fontsize=8)
    ax.set_xticks(x, labels)
    ax.set(ylabel="ms per 512 x 512 frame", title="What one frame costs")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(IMG / "latency.png", dpi=160)
    plt.close(fig)


def targets(s: dict) -> None:
    t = s["targets"]
    xs = sorted(t, key=float)
    sec = [t[x]["seconds_of_data"] for x in xs]
    fig, ax = plt.subplots(figsize=(5, 3.3))
    for key, color in (("recall", OFF), ("precision", LIVE)):
        m = [t[x][key]["mean"] for x in xs]
        ax.plot(sec, m, "-o", color=color, label=key, ms=4)
        ax.fill_between(
            sec,
            [t[x][key]["low"] for x in xs],
            [t[x][key]["high"] for x in xs],
            color=color,
            alpha=0.15,
            lw=0,
        )
    ax.set(title="Cells available as targets", xlabel="seconds of data", ylim=(0, 1.02))
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(IMG / "targets.png", dpi=160)
    plt.close(fig)


def example() -> None:
    from livetrace import metrics, motion, realtime, segment, sim

    cfg = sim.SimConfig(photons=1.0, seed=1)
    rec = sim.simulate(cfg)
    mc = motion.correct_offline(rec.movie)
    det = segment.detect(mc.corrected)
    c, _ = segment.extract(mc.corrected, det.comps)
    seen = rec.visible > 0.02
    m = metrics.match_footprints(det.comps.dense(), rec.footprints[seen], rec.core[seen])
    stream = realtime.Stream(rec.movie[:600], backend="numpy")
    rt = stream.run(rec.movie[600:])
    stream.close()
    m_rt = metrics.match_footprints(stream.comps.dense(), rec.footprints[seen], rec.core[seen])

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3))
    axes[0].imshow(rec.movie[100], cmap="gray", vmax=4)
    axes[0].set_title("One raw frame")
    axes[1].imshow(rec.movie.mean(axis=0), cmap="gray")
    axes[1].set_title("Average before correction")
    axes[2].imshow(mc.template, cmap="gray")
    axes[2].set_title("Average after correction")
    axes[3].imshow(mc.template, cmap="gray")
    dense = det.comps.dense()
    matched = set(m.found.tolist())
    for k in range(len(dense)):
        axes[3].contour(
            dense[k],
            levels=[0.3 * dense[k].max()],
            colors=[OFF if k in matched else LIVE],
            linewidths=0.8,
        )
    axes[3].set_title("Cells found (red: no true cell)")
    for ax in axes:
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(IMG / "example_field.png", dpi=160)
    plt.close(fig)

    # One cell three ways: the truth, the offline trace, the real-time trace.
    truth = rec.traces[seen]
    rt_by_truth = dict(zip(m_rt.truth.tolist(), m_rt.found.tolist()))
    both = [(a, b) for a, b in zip(m.found, m.truth) if b in rt_by_truth]
    both.sort(key=lambda p: -float(truth[p[1]].max() - truth[p[1]].min()))
    fig, axes = plt.subplots(3, 1, figsize=(11, 5), sharex=True)
    t = np.arange(600, cfg.n_frames) / cfg.fps
    z = lambda v: (v - np.nanmedian(v)) / max(np.nanstd(v), 1e-9)
    for ax, (k_off, k_true) in zip(axes, both[:3]):
        ax.plot(t, z(c[k_off, 600:]), color=OFF, lw=0.6, label="offline")
        ax.plot(t, z(rt[rt_by_truth[k_true]]), color=LIVE, lw=0.6, alpha=0.8, label="real time")
        ax.plot(t, z(truth[k_true, 600:]), color=INK, lw=1.2, label="truth")
        ax.set_yticks([])
    axes[0].legend(frameon=False, ncol=3, fontsize=8, loc="upper right")
    axes[-1].set_xlabel("seconds")
    fig.suptitle("Three cells at 1 photon per pixel per frame")
    fig.tight_layout()
    fig.savefig(IMG / "example_traces.png", dpi=160)
    plt.close(fig)


def main() -> None:
    s = json.loads((ROOT / "results" / "summary.json").read_text())
    accuracy(s)
    agreement(s)
    if "latency" in s:
        latency(s)
    if "targets" in s:
        targets(s)
    if "--example" in sys.argv:
        example()


if __name__ == "__main__":
    main()
