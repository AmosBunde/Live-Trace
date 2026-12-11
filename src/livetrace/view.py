"""A live page for a recording as it streams.

``livetrace view`` simulates a recording, runs the streaming pipeline on it at the
frame rate, and serves one page on localhost. The page shows the corrected frame, a
rolling average, the traces of the brightest cells, a histogram of how strongly every
cell is responding right now, and a noise measure. Standard library only.
"""

from __future__ import annotations

import base64
import json
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from . import experiments, metrics, realtime, sim

PAGE = Path(__file__).with_name("view.html")


def _b64(img: np.ndarray, lo: float, hi: float) -> str:
    scaled = np.clip((img - lo) / max(hi - lo, 1e-9), 0, 1) * 255
    return base64.b64encode(scaled.astype(np.uint8).tobytes()).decode("ascii")


def frames(
    photons: float,
    seed: int,
    fps: float = 30.0,
    shown: int = 8,
    window: int = 150,
    backend: str = "rust",
):
    """Yield one message per frame, paced at the frame rate."""
    cfg = sim.SimConfig(photons=photons, seed=seed)
    rec = sim.simulate(cfg)
    stream = realtime.Stream(
        rec.movie[: experiments.INIT], backend=experiments.require_backend(backend)
    )
    rolling = stream.template.astype(np.float32).copy()
    hi = float(np.percentile(stream.template, 99.9)) * 2.5
    history: deque = deque(maxlen=window)
    for k in range(experiments.INIT, cfg.n_frames):
        tick = time.perf_counter()
        c = stream.process(rec.movie[k])
        corrected = np.asarray(stream.engine.last_corrected())
        rolling += (corrected - rolling) / 30.0  # about one second
        history.append(np.pad(c, (0, max(0, 400 - len(c))), constant_values=np.nan)[:400])
        recent = np.asarray(history)[:, : len(c)]
        noise = np.nanstd(np.diff(recent, axis=0), axis=0) / np.sqrt(2) if len(recent) > 3 else None
        z = (
            (c - np.nanmedian(recent, axis=0)) / np.maximum(noise, 1e-6)
            if noise is not None
            else c * 0
        )
        snr = (
            [metrics.trace_snr(recent[:, j]) for j in range(min(len(c), 40))]
            if len(recent) > 30
            else []
        )
        msg = {
            "frame": k,
            "size": [cfg.height, cfg.width],
            "image": _b64(corrected, 0, hi),
            "average": _b64(rolling, 0, hi / 2.5),
            "traces": [round(float(v), 3) for v in z[:shown]],
            "histogram": np.histogram(np.clip(z, -3, 12), bins=15, range=(-3, 12))[0].tolist(),
            "cells": len(c),
            "shift": [round(float(v), 2) for v in stream.shifts[-1]],
            "latency_ms": round(stream.latencies[-1] * 1e3, 2),
            "snr": round(float(np.nanmedian(snr)), 2) if snr else None,
        }
        yield msg
        time.sleep(max(0.0, 1.0 / fps - (time.perf_counter() - tick)))
    stream.close()


def serve(port: int, photons: float, seed: int, backend: str = "rust") -> None:
    experiments.require_backend(backend)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:  # keep the terminal quiet
            return

        def do_GET(self) -> None:
            if self.path == "/":
                body = PAGE.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    for msg in frames(photons, seed, backend=backend):
                        self.wfile.write(f"data: {json.dumps(msg)}\n\n".encode())
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)

    print(f"Live view at http://127.0.0.1:{port}/ (simulating a recording first; Ctrl-C stops)")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
