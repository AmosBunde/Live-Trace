"""Command line: run the experiments, summarize them, or watch a recording live."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp

from . import experiments as ex


def _cond(args):
    return ex.condition(*args)


def _sess(args):
    return ex.session_pair(*args)


def _vol(args):
    return ex.volume_case(*args)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="livetrace", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("conditions", "sessions", "volume"):
        p = sub.add_parser(name, help=f"run the {name} experiment")
        p.add_argument("--workers", type=int, default=3)
    sub.add_parser("latency", help="time the per-frame step on 512 x 512 frames")
    sub.add_parser("summarize", help="collect every run into results/summary.json")
    v = sub.add_parser("view", help="stream a simulated recording to a live page")
    v.add_argument("--port", type=int, default=8765)
    v.add_argument("--photons", type=float, default=1.0)
    v.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)

    if args.cmd == "conditions":
        jobs, fn = ex.condition_grid(), _cond
    elif args.cmd == "sessions":
        jobs, fn = [(a, s) for a in (0.0, 1.0, 2.0) for s in ex.SEEDS], _sess
    elif args.cmd == "volume":
        jobs, fn = [(p, s) for p in (0.25, 1.0, 4.0) for s in ex.SEEDS], _vol
    elif args.cmd == "latency":
        print(json.dumps(ex.latency()["rows"], indent=1))
        return
    elif args.cmd == "summarize":
        from . import summary

        print(json.dumps(summary.build()["predictions"], indent=1))
        return
    else:
        from . import view

        view.serve(args.port, args.photons, args.seed)
        return

    with mp.get_context("spawn").Pool(args.workers) as pool:
        for k, _ in enumerate(pool.imap_unordered(fn, jobs), 1):
            print(f"{args.cmd}: {k}/{len(jobs)} done", flush=True)


if __name__ == "__main__":
    main()
