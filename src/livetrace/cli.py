"""Command line: run the experiments, summarize them, or watch a recording live."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp

from . import experiments as ex


def _cond(args):
    *job, backend, force = args
    return ex.condition(*job, backend=backend, force=force)


def _sess(args):
    *job, force = args
    return ex.session_pair(*job, force=force)


def _vol(args):
    *job, force = args
    return ex.volume_case(*job, force=force)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="livetrace", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    backend_help = (
        "the per-frame step to stream with; the run stops if the Rust step is asked for "
        "and not installed (default: rust)"
    )
    for name in ("conditions", "sessions", "volume"):
        p = sub.add_parser(name, help=f"run the {name} experiment")
        p.add_argument("--workers", type=int, default=3)
        p.add_argument(
            "--force",
            action="store_true",
            help="run again even where a result file exists, as after a change to the code",
        )
        if name == "conditions":
            p.add_argument(
                "--backend", choices=("rust", "numpy"), default="rust", help=backend_help
            )
    lat = sub.add_parser("latency", help="time the per-frame step on 512 x 512 frames")
    lat.add_argument("--backend", choices=("rust", "numpy"), default="rust", help=backend_help)
    lat.add_argument("--name", default="latency", help="name of the result file")
    sub.add_parser("summarize", help="collect every run into results/summary.json")
    v = sub.add_parser("view", help="stream a simulated recording to a live page")
    v.add_argument("--port", type=int, default=8765)
    v.add_argument("--photons", type=float, default=1.0)
    v.add_argument("--seed", type=int, default=1)
    v.add_argument("--backend", choices=("rust", "numpy"), default="rust", help=backend_help)
    args = ap.parse_args(argv)

    if args.cmd == "conditions":
        ex.require_backend(args.backend)
        jobs = [(*job, args.backend, args.force) for job in ex.condition_grid()]
        fn = _cond
    elif args.cmd == "sessions":
        jobs = [(a, s, args.force) for a in (0.0, 1.0, 2.0) for s in ex.SEEDS]
        fn = _sess
    elif args.cmd == "volume":
        jobs = [(p, s, args.force) for p in (0.25, 1.0, 4.0) for s in ex.SEEDS]
        fn = _vol
    elif args.cmd == "latency":
        rows = ex.latency(name=args.name, backend=args.backend)["rows"]
        print(json.dumps(rows, indent=1))
        return
    elif args.cmd == "summarize":
        from . import summary

        print(json.dumps(summary.build()["predictions"], indent=1))
        return
    else:
        from . import view

        view.serve(args.port, args.photons, args.seed, args.backend)
        return

    with mp.get_context("spawn").Pool(args.workers) as pool:
        for k, _ in enumerate(pool.imap_unordered(fn, jobs), 1):
            print(f"{args.cmd}: {k}/{len(jobs)} done", flush=True)


if __name__ == "__main__":
    main()
