# Plan: real-time against offline calcium imaging, scored on ground truth

Written on 11 December 2026, before any code in this repository existed and before any
run. This file is not edited after results are seen. Changes are added at the bottom as
dated amendments.

## Question

A two-photon microscope records faint, noisy, moving images of neurons. Software turns
them into one activity trace per cell. There are two ways to run that software. Offline,
it sees the whole recording and can take its time. In real time, it sees one frame at a
time, must answer within tens of milliseconds, and cannot look ahead.

**How much accuracy does the real-time method give up against the offline one, and what
does each frame cost in time?**

The offline pipeline is the benchmark for the real-time one. Both are scored against
ground truth that is exact, because the recordings are simulated.

## What is built

1. **Simulator.** Movies of a field of cells with known footprints and known activity.
   Cells overlap. Light is counted in photons, so noise is Poisson and grows as the
   signal gets fainter. The field moves from frame to frame. A neuropil background rises
   and falls with the population. Later sessions of the same field are shifted and
   rotated, lose some cells and gain others. A volume version gives a reference stack
   for registering one imaging plane in depth.
2. **Offline pipeline.** Motion correction with a template refined over several passes;
   cell detection; separation of overlapping cells by constrained matrix factorization;
   traces; matching of cells across sessions.
3. **Real-time pipeline.** The same steps on a stream. It starts from a short
   initialization period, corrects each frame against a fixed template, reads every
   cell's trace from the frame with a precomputed solve, and looks for new cells in the
   residual in a worker thread. The per-frame step exists twice: a NumPy reference and a
   Rust extension (FFT, shift and trace solve, multi-threaded). Tests require the two to
   agree.
4. **Live view.** A local page that shows frames, a rolling average, traces, a response
   histogram and a noise measure while a recording streams.
5. **Record of how each result was produced.** Every result file carries the commit, the
   configuration, the seed, package versions and timings.
6. **Comparison with an existing tool on real data.** Suite2p and this pipeline on one
   labeled Neurofinder recording. This step needs about 1 GB of download and a large
   install. If the machine cannot take it, the report says so and the prediction is
   left unscored.

## Conditions

- Field: 160 x 160 pixels, 60 cells of radius about 4.5 pixels, 3,000 frames at 30 Hz.
- Light level: peak photons per pixel per frame from a cell at rest, at 0.25, 0.5, 1, 2
  and 4. "Middle" means 1.
- Motion: a correlated random walk with a standard deviation of 0.5, 2 or 4 pixels.
  "Middle" means 2.
- Five seeds per condition. Intervals are 95% bootstrap intervals over seeds.
- Latency is measured separately on 512 x 512 frames with 300 cells, the size of a
  common two-photon frame, one frame at a time, single process.

## Measures

- **Motion:** root-mean-square error of the estimated shift against the true shift, in
  pixels.
- **Detection:** a found cell matches a true cell when their footprints have a cosine
  similarity of at least 0.5, matched one to one. Precision, recall and F1.
- **Traces:** Pearson correlation between an extracted trace and the true noiseless
  fluorescence of the matched cell.
- **Agreement:** correlation between the real-time and offline traces of the same cell.
- **Latency:** time from a frame arriving to its traces being available: median, 95th
  and 99th percentile, and the worst frame.
- **Signal-to-noise ratio** of a trace: peak response over the noise estimated from
  frame-to-frame differences.

## Predictions

Written before any run. Each is scored supported, mixed or not supported.

1. **Motion error.** At the middle light level the offline error is at most 0.15 pixels
   and the real-time error at most 0.30. At the lowest light level the real-time error
   is more than twice the offline error.
2. **Motion size does not matter inside the search range.** Offline error changes by
   less than 25% between motion of 0.5 and 4 pixels at the middle light level.
3. **Detection.** Offline F1 is at least 0.85 at the middle light level and at most 0.60
   at the lowest.
4. **Separating overlapping cells helps only where cells overlap.** Against a plain
   average over each cell's pixels, the factorized traces correlate with truth better by
   at least 0.10 for cells that share more than 20% of their footprint with a neighbor,
   and by less than 0.02 for cells that share less than 5%.
5. **Real-time agrees with offline on the cells both find, and finds fewer.** At the
   middle light level the median correlation between real-time and offline traces is at
   least 0.90, and real-time recall after a 20-second start is at least 10 points below
   offline recall.
6. **Latency.** On 512 x 512 frames with 300 cells the NumPy reference stays under the
   33 ms a 30 Hz stream allows at the 95th percentile. The Rust step is at least three
   times faster at the median and under 10 ms at the 95th percentile. Going from four
   threads to eight gains less than 1.3 times.
7. **Finding cells fast enough to target them.** At the middle light level, 10 seconds
   of data are enough to find at least half the cells with precision of at least 0.90,
   and 40 seconds find at least 80%.
8. **The same cells across sessions.** With 20% of cells replaced, a shift of up to 8
   pixels and a rotation of up to 2 degrees, offline matching reaches F1 of at least
   0.90. Ignoring rotation drops it below 0.80 at 2 degrees. Live, one second of frames
   places the field within 0.5 pixels at the middle light level.
9. **A plane in a reference volume.** One second of frames places the imaging plane
   within one plane of its true depth (median) at the middle light level; the whole
   session within half a plane.
10. **Against Suite2p on real data.** On the Neurofinder recording, Suite2p's F1 against
    the human labels is higher than this pipeline's by at least 0.10, and both are
    below 0.70.

## Limits fixed in advance

- Motion is rigid: the whole frame shifts together. Real tissue also warps.
- The simulator's cells are simpler than real ones: no dendrites, no nuclear shadow, no
  bleaching, one indicator.
- One laptop, CPU only. Latency numbers describe this machine.
- The noise model is photon counting plus a small read noise. Real detectors add more.
