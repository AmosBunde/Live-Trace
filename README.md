# Live-Trace

Real-time against offline calcium imaging, scored on ground truth.

When a calcium imaging experiment is processed frame by frame while it runs, how much
accuracy is given up against processing the whole recording afterwards, and what does
one frame cost? This repository builds both pipelines, a simulator that knows the true
answer, and the measurements between them.

The full write-up is in [REPORT.md](REPORT.md). The predictions it scores were fixed in
[PLAN.md](PLAN.md) before any code was written.

![One simulated recording](docs/img/example_field.png)

## Architecture

One simulated recording feeds two pipelines, and both are scored against the truth the
simulator knows.

[![Live-Trace architecture](docs/diagrams/architecture.png)](docs/diagrams/architecture.html)

The interactive version is [docs/diagrams/architecture.html](docs/diagrams/architecture.html).
Download it and open it in a browser: hovering a box shows its details, clicking it traces
its connections and gives links to its source code, and three guided views walk through the offline path, the streaming
path and the parts beyond one session. GitHub shows images only, so the same details
are in the table below.

<details>
<summary>What each box is</summary>

| Part | What it does | Detail | Source |
|---|---|---|---|
| Simulator | frames + ground truth | 160x160, 30 Hz | [simulate()](src/livetrace/sim.py#L227) |
| Motion correction | whole movie, sub-pixel | 0.13 px error | [correct_offline()](src/livetrace/motion.py#L102) |
| Cell detection | footprints + traces | F1 0.92 | [detect()](src/livetrace/segment.py#L219) |
| Scoring | against ground truth | 10 predictions | [match_footprints()](src/livetrace/metrics.py#L29) |
| summary.json | verdicts + figures |  | [build()](src/livetrace/summary.py#L35) |
| Stream | 20 s start, then live |  | [Stream](src/livetrace/realtime.py#L127) |
| Per-frame step | NumPy or Rust | 4.7 ms median | [Engine (Rust)](rust/src/lib.rs#L78), [NumpyEngine](src/livetrace/realtime.py#L27) |
| New-cell search | worker thread |  | [Stream](src/livetrace/realtime.py#L127) |
| Live view | browser, server-sent events |  | [live view server](src/livetrace/view.py) |
| Session matching | shift + rotation | F1 0.90 | [match_cells()](src/livetrace/sessions.py#L77) |
| Volume placement | plane in a 30-plane stack |  | [locate()](src/livetrace/volume.py#L45) |
| Real recording | Neurofinder + Suite2p | 330 labeled cells | [comparison script](scripts/realdata.py) |

</details>

## One streaming session

What happens to a simulated 100-second recording as it arrives, frame by frame.

[![One streaming session](docs/diagrams/session.png)](docs/diagrams/session.html)

Interactive version: [docs/diagrams/session.html](docs/diagrams/session.html).

<details>
<summary>Each step, with the measured figures</summary>

| # | Step | From and to | Detail |
|---|---|---|---|
| 1 | frames 1 to 600 | Microscope to Stream | 160 x 160 pixels, 1 photon per pixel per frame, 2 pixels of motion |
| 2 | template + first cells | Stream to Frame step | The start finds 79% of the cells at middle light and takes about 16 s to compute |
| 3 | ready | Frame step to Stream |  |
| 4 | frame 601 | Microscope to Stream | One new frame every 33 ms |
| 5 | register + extract | Stream to Frame step | Cross-correlation against the fixed template, then one least-squares step for all traces |
| 6 | shift, traces | Frame step to Stream | Motion error 0.13 pixels; 4.7 ms median on a 512 x 512 frame with Rust on four threads |
| 7 | frame + traces | Stream to Live view | Server-sent events to the browser page |
| 8 | residual, binned | Stream to Search | What the known cells do not explain, kept in a ring buffer |
| 9 | new cells | Search to Stream | With the search running, slow frames got slower and less predictable |
| 10 | merge at a fixed frame | Stream to Frame step | Fixed so that a run gives the same answer every time; the loop waits if the search is late (worst wait 7.0 s) |
| 11 | model updated | Frame step to Stream | By the end the stream has found 99% of the cells |
| 12 | cells, traces, latency | Stream to Scoring | Traces agree with the offline pipeline at 0.97 |

</details>

## What is in it

| Part | What it does | Where |
|---|---|---|
| Simulator | Two-photon recordings with photon noise, motion, overlapping cells and background glow, where every cell, trace and shift is known | `src/livetrace/sim.py` |
| Motion correction | Frame-to-template registration by cross-correlation, to a fraction of a pixel | `src/livetrace/motion.py` |
| Cell detection and traces | Finds cells from their activity, separates overlapping ones, extracts one trace per cell | `src/livetrace/segment.py` |
| Streaming pipeline | A 20-second start, then one frame at a time: register, extract traces, look for new cells in a worker thread | `src/livetrace/realtime.py` |
| Rust per-frame step | The same per-frame step in Rust (PyO3, rustfft, rayon), tested to agree with the NumPy one | `rust/src/lib.rs` |
| Sessions | Finds the shift and rotation between two sessions and matches their cells | `src/livetrace/sessions.py` |
| Reference volume | Places an imaging plane in a stack of planes | `src/livetrace/volume.py` |
| Live view | A browser page that shows the corrected frame, a rolling average, how strongly each cell is responding and eight traces, as frames arrive | `src/livetrace/view.py` |
| Real data | This pipeline and Suite2p on a human-labeled Neurofinder recording | `scripts/realdata.py` |

## Results in short

Ten predictions: three supported, five mixed, two not supported.

| Measure, at middle light | Offline | Real time |
|---|---|---|
| Motion error | 0.13 px | 0.13 px |
| Cells found | 99% | 79% after a 20 s start, 99% by the end |
| Trace agreement between the two | | 0.97 |

| Per-frame time, 512 x 512, 266 cells | Median | 95th percentile |
|---|---|---|
| NumPy, 1 thread | 8.2 ms | 9.7 ms |
| Rust, 4 threads | 4.7 ms | 6.3 ms |

- Ten seconds of data found 59% of the cells at 94% precision; 40 seconds found 92%.
- Cells were matched across sessions with an F1 of 0.90.
- On the real recording Suite2p scored an F1 of 0.42 against the human labels and this
  pipeline 0.33.
- The Rust step was 1.75 times faster than NumPy, not the three times predicted.
- Looking for new cells in a worker thread made slow frames slower and less
  predictable, and merging new cells at a fixed frame can stall the frame loop.

![Accuracy by light level](docs/img/accuracy_by_light.png)

## Running it

Needs Python 3.11 or later, [uv](https://docs.astral.sh/uv/) and a Rust toolchain.

```bash
uv sync --extra dev --extra rust    # the rust extra builds the Rust step from rust/
uv run pytest
```

The Rust step is a dependency like any other, so a later `uv sync` keeps it as long as
`--extra rust` is given. The experiments stream with the Rust step and stop with an
error if it is not installed; `--backend numpy` runs the NumPy step on purpose.

The experiments, in the order the report uses them. Each run writes one file under
`results/runs/`. A run is skipped if its file exists, was made with the same settings
and holds everything asked for. The code version is not compared: after changing the
code, add `--force` to run again. `results/summary.json` lists under `run_commits` which
commits the runs came from.

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
uv run livetrace conditions --workers 3     # 35 recordings, about 45 minutes on a laptop
uv run livetrace sessions --workers 3       # 15 session pairs
uv run livetrace volume --workers 3         # 15 depth placements
uv run livetrace latency                    # run this with nothing else on the machine
uv run livetrace latency --name latency_repeat   # a second pass, to see what repeats
uv run python scripts/posthoc_edge.py       # where the false detections are
uv run python scripts/posthoc_stack.py      # does the reference stack limit depth
uv run livetrace summarize                  # builds results/summary.json and the verdicts
uv run python scripts/figures.py --example  # charts into docs/img/
```

The live view:

```bash
uv run livetrace view --port 8765           # then open http://127.0.0.1:8765
```

### The real recording

`scripts/realdata.py` expects the first 1,500 frames of
[Neurofinder](http://neurofinder.codeneuro.org/) recording 00.00 as one 16-bit TIFF at
`data/neurofinder/tif/first1500.tif`, and the recording's `regions.json` at
`data/neurofinder/regions.json`. The download holds one TIFF image per frame; stack the
first 1,500 in name order. Suite2p lives in its own environment because it brings
PyTorch with it.

```bash
uv sync --extra dev --extra rust --extra real
uv run python scripts/realdata.py livetrace
path/to/suite2p-env/bin/python scripts/realdata.py suite2p
uv run python scripts/realdata.py score
```

## Layout

```
PLAN.md          predictions, fixed before the code
REPORT.md        what happened, prediction by prediction
src/livetrace/   simulator, pipelines, experiments, scoring, live view
rust/            the per-frame step in Rust
scripts/         figures, the two added checks, the real-data comparison
tests/           13 tests, including Rust against NumPy
results/         one file per run, summary.json, and the cell positions found on real data
docs/img/        figures
docs/diagrams/   architecture and session diagrams (image, interactive HTML, source)
```

## Limits

The main results are from simulated recordings with rigid motion and simple cells, five
seeds per condition, timed on one laptop processor. The real-data comparison is one
recording. REPORT.md lists these in full.

## License

MIT.
