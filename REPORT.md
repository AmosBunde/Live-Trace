# Live-Trace: report

**Question.** When calcium imaging is processed frame by frame during an experiment, how
much accuracy is given up against processing the whole recording afterwards, and what
does one frame cost?

**How it was answered.** A simulator makes two-photon recordings where every cell, every
trace and every motion shift is known. An offline pipeline and a streaming pipeline
process the same recordings and are scored against that truth. The streaming pipeline's
per-frame step exists twice, in NumPy and in Rust. A second part matches cells across
sessions and places a plane in a reference volume. A last part runs the offline detection
and Suite2p on one real, human-labeled recording.

Ten predictions were written in [PLAN.md](PLAN.md) and committed before any code. This
report scores each one from the result files. Three were supported, five were mixed (some
clauses held and some did not) and two were not supported.

## Verdicts

| # | Prediction | Verdict |
|---|---|---|
| 1 | Motion error stays low for both pipelines; real time is more than twice as bad in the faintest light | Mixed |
| 2 | Offline motion error barely depends on how large the motion is | Supported |
| 3 | Offline detection is good at middle light and poor in the faintest light | Mixed |
| 4 | Separating overlapping cells helps where cells overlap and nowhere else | Not supported |
| 5 | Real-time traces agree with offline traces; real time finds fewer cells after a short start | Supported |
| 6 | Both per-frame steps fit a 30 Hz budget; Rust is at least three times faster | Mixed |
| 7 | Ten seconds of data is enough to find half the cells for targeting | Supported |
| 8 | Cells can be matched across sessions; ignoring rotation breaks the match | Mixed |
| 9 | A plane can be placed in a reference volume to within one plane live, half a plane offline | Not supported |
| 10 | Suite2p beats this pipeline on real data, and neither is close to the human labels | Mixed |

## What was run

| Part | Runs | Settings |
|---|---|---|
| Light and motion | 35 | 160 x 160 pixels, 60 cells, 3,000 frames at 30 Hz. Light at 0.25, 0.5, 1, 2 and 4 photons per pixel per frame with motion of 2 pixels; motion of 0.5, 2 and 4 pixels at 1 photon. Five seeds each. |
| Sessions | 15 | A second session shifted by up to 8 pixels, rotated by 0, 1 or 2 degrees, with 20% of cells replaced. 1,800 frames per session. Five seeds per angle. |
| Reference volume | 15 | 30 planes, a reference stack of 60 frames per plane, a 900-frame recording at an unknown depth. Light at 0.25, 1 and 4. Five seeds each. |
| Latency | 2 passes | 512 x 512 frames, 266 cells, 590 timed frames per variant, on an Intel Core i7-10610U laptop. |
| Real data | 1 | Neurofinder 00.00, first 1,500 of 3,024 frames, 330 labeled cells. |

"Middle light" below means 1 photon per pixel per frame with motion of 2 pixels. Numbers
are means over five seeds, with a 95% bootstrap interval in brackets where one is given.
A found cell counts as true when its footprint matches a true cell's with cosine
similarity of at least 0.5.

![One simulated recording](docs/img/example_field.png)

## 1. Motion error: mixed

At middle light both pipelines measured the frame shift to 0.13 pixels (offline 0.132
[0.127, 0.137], real time 0.132 [0.127, 0.135]). Both are inside the limits I set (0.15
and 0.30).

I predicted that in the faintest light the real-time error would be more than twice the
offline error. It was not: 0.248 against 0.247 pixels, a ratio of 1.00. The real-time
template is built from the first 20 seconds and never updated, and that did not cost
any accuracy here.

| Light (photons) | Offline (px) | Real time (px) |
|---|---|---|
| 0.25 | 0.247 | 0.248 |
| 0.5 | 0.178 | 0.178 |
| 1 | 0.132 | 0.132 |
| 2 | 0.101 | 0.101 |
| 4 | 0.081 | 0.081 |

The two did not separate at any motion size either: 0.137 pixels offline against 0.137
in real time at 4 pixels of motion.

## 2. Motion size: supported

Offline motion error was 0.122 pixels at 0.5 pixels of motion and 0.137 at 4 pixels, a
change of 12.5%. I predicted less than 25%.

Simulated motion is capped at 9 pixels per axis so that every shift stays inside the 12
pixels the pipelines search. At 4 pixels of motion the cap is reached on about one frame
in twenty, so that condition has somewhat less motion than its name says.

## 3. Detection: mixed

At middle light the offline pipeline found 98.6% of the cells with a precision of 0.87,
an F1 of 0.92 [0.89, 0.95]. I predicted at least 0.85.

In the faintest light I predicted F1 would fall to 0.60 or below. It fell to 0.67 [0.62,
0.71], so detection held up better than I expected.

| Light (photons) | Precision | Recall | F1 |
|---|---|---|---|
| 0.25 | 0.78 | 0.59 | 0.67 |
| 0.5 | 0.85 | 0.83 | 0.84 |
| 1 | 0.87 | 0.99 | 0.92 |
| 2 | 0.85 | 1.00 | 0.92 |
| 4 | 0.82 | 1.00 | 0.90 |

![Accuracy by light level](docs/img/accuracy_by_light.png)

## 4. Separating overlapping cells: not supported

The offline pipeline separates overlapping cells by fitting all footprints together. The
simple alternative averages the pixels inside each cell. I predicted the fit would beat
the average by at least 0.10 in correlation with the true trace where cells overlap by
more than 20%, and by less than 0.02 where they overlap by less than 5%.

Both clauses failed, and in the opposite direction to what I expected:

| Overlap with neighbors | Cells | Gain from the fit |
|---|---|---|
| More than 20% | 46 | 0.007 [-0.008, 0.021] |
| 5% to 20% | 194 | 0.026 [0.018, 0.034] |
| Less than 5% | 1,734 | 0.024 [0.022, 0.026] |

The fit gives a small gain for cells that sit alone, and no measurable gain for cells
that overlap heavily.

How far to trust this table. The "Cells" column counts a cell once for every recording
it was found in. A seed gives the same cells at every light and motion level, so the
five seeds give 289 different cells in all, each seen in up to seven recordings. The 46
entries in the first row are only 8 different cells. The intervals treat every entry as
independent, so all three are narrower than the data supports, and the first row rests
on too few cells to settle the first clause either way.

I have not tested why. The fit also removes the background glow around each cell, which
the plain average does not, and that would explain a gain that does not depend on
overlap. That is a guess until it is measured.

## 5. Real time against offline: supported

At middle light the real-time traces agreed with the offline traces with a median
correlation of 0.971 [0.966, 0.976]. I predicted at least 0.90.

After its 20-second start the real-time pipeline had found 79% of the cells, against 99%
for the offline pipeline with the whole recording: a gap of 19 points, where I predicted
at least 10. By the end of the recording the real-time pipeline had found 99% as well,
at a precision of 0.83 against 0.87 offline.

Against the true traces, the offline traces correlated at 0.56 and the real-time traces
at 0.52 at middle light, rising to 0.79 and 0.78 at the brightest level. The two
pipelines agree with each other far better than either agrees with the truth. Noise in
the recording that both share would produce that pattern; I did not measure how much of
the distance it accounts for.

![Trace agreement](docs/img/trace_agreement.png)

![Three cells](docs/img/example_traces.png)

## 6. Latency: mixed

Per-frame time on 512 x 512 frames, new-cell search off. The plan said 300 cells. The
recording was simulated with 300; the timed frames carry the 266 that the 20-second
start detected.

| Step | Threads | Median (ms) | 95th percentile (ms) | Repeat pass: median, 95th (ms) |
|---|---|---|---|---|
| NumPy | 1 | 8.2 | 9.7 | 8.7, 11.2 |
| NumPy | 4 | 7.8 | 9.8 | 7.8, 9.2 |
| Rust | 1 | 8.1 | 14.4 | 7.8, 14.6 |
| Rust | 2 | 5.8 | 8.4 | 6.3, 8.6 |
| Rust | 4 | 4.7 | 6.3 | 4.9, 6.2 |
| Rust | 8 | 5.9 | 13.3 | 5.6, 12.2 |

Three clauses held. The NumPy step's 95th percentile is under the 33 ms a 30 Hz stream
allows. The best Rust variant's 95th percentile is under 10 ms. Eight threads gained
nothing over four; they were slower, on a processor with four cores.

One clause failed. I predicted the Rust step would be at least three times faster than
NumPy at the median. With four threads it was 1.75 times faster than NumPy on one thread
(1.79 in the repeat pass). With one thread it was about the same: 1.00 times in the
first pass and 1.12 in the repeat. I did not profile where the time goes, so I cannot
say which part of the frame limits it.

![Latency](docs/img/latency.png)

**What the search for new cells costs the frame loop is not measured yet.** An earlier
version of this report gave a table of frame times with the search on and concluded that
the search disturbs the frame loop. That table is withdrawn. The run behind it streamed
600 frames, and the search needs 600 frames to fill its buffer before it starts, so no
search ran in it: the cell count was 266 at the start and at the end. Its slow frames
came from something else, which I cannot name. The latency run now streams 1,500 frames,
counts the searches and merges in each row and stops if there were none. That corrected
run has not completed yet, so this report has no number for it.

**The merge blocks.** New cells are merged at a fixed frame so that a run gives the same
answer every time. If the search has not finished by then, the frame loop waits. Across
the 35 main recordings (160 x 160 frames) the typical frame took 1.5 ms (the median of
the 35 per-recording medians), every recording had at least one frame over 33 ms, and
the worst single frame took 7.0 seconds. A system that must never miss a frame cannot
use this design as it stands.

## 7. Finding cells to target: supported

Detection run on only the first seconds of a recording, at middle light:

| Data used | Precision | Recall | Compute time |
|---|---|---|---|
| 5 s | 0.90 | 0.26 | 2.6 s |
| 10 s | 0.94 [0.90, 0.97] | 0.59 [0.54, 0.65] | 6.1 s |
| 20 s | 0.90 | 0.79 | 14.0 s |
| 40 s | 0.91 | 0.92 [0.89, 0.94] | 26.4 s |

I predicted that 10 seconds would find at least half the cells at a precision of at
least 0.90, and that 40 seconds would find at least 80%. Both held.

![Targets](docs/img/targets.png)

## 8. Cells across sessions: mixed

With the rotation searched for, matched cells scored an F1 of 0.898 [0.880, 0.915] over
the 15 session pairs. I predicted at least 0.90; it missed by the smallest margin, and
the interval reaches above it. With the true footprints in place of the detected ones
the score was 0.943, a difference of 0.04.

I predicted that ignoring a 2-degree rotation would push F1 below 0.80. It fell to 0.837
[0.811, 0.863], less than I predicted.

One second of frames from the new session placed the field within 0.32 pixels [0.23,
0.43] of its true position; I predicted within 0.5. Five seconds did no better (0.35).
The whole session gave 0.17. Finding the placement took 0.2 seconds on average [0.18,
0.23]; it tries 25 angles. That makes it a step for the start of a session, not for
every frame.

## 9. A plane in a reference volume: not supported

| Light (photons) | Depth error, 1 s of frames (planes) | Depth error, whole session (planes) |
|---|---|---|
| 0.25 | 1.04 | 0.70 |
| 1 | 1.05 | 0.72 |
| 4 | 0.70 | 0.71 |

These are medians over five seeds. I predicted within one plane from one second and
within half a plane from the whole session. At middle light both missed: 1.05 and 0.72.
Sideways placement was good in both cases (0.39 pixels live, 0.23 offline).

The whole-session error did not improve with more light, which points away from photon
noise. One check was added after seeing this (see below).

## 10. Against Suite2p on real data: mixed

Both tools ran on the first 1,500 frames of Neurofinder 00.00 and were scored against the
330 human-drawn cells. A found cell matches a labeled one when their centres are within
5 pixels, one to one.

| Tool | Cells found | Matched | Precision | Recall | F1 | Run time |
|---|---|---|---|---|---|---|
| Suite2p 1.1.0, regions it classifies as cells | 289 | 129 | 0.45 | 0.39 | 0.42 | 116 s |
| This pipeline | 283 | 101 | 0.36 | 0.31 | 0.33 | 403 s |

I predicted Suite2p would lead by at least 0.10 in F1 and that both would score below
0.70. Both scored below 0.70. Suite2p led by 0.087, just under the margin I predicted.
Suite2p was also 3.5 times faster.

What to keep in mind when reading this table:

- The matching rule and the use of 1,500 frames were chosen after the plan was written,
  but before either tool was scored. Each tool was run once, with no tuning against the
  labels.
- Suite2p ran with its default settings, apart from the frame rate (7 Hz), the indicator
  decay time (1.25 s), running on the processor, skipping its registration metrics and
  deleting its working copy of the movie. Counting all 876 regions it found, and not
  only those it classifies as cells, gives recall 0.48 and precision 0.18.
- This pipeline ran with a cell radius of 6 pixels, up to 600 cells, a shift search of
  20 pixels, and the corrected movie averaged three frames at a time to fit in memory.
- Both tools find cells from their activity. A labeled cell that did not fire in these
  1,500 frames cannot be found by either. I did not measure how many of the 330 that is.
- It is one recording.

## Checks added after the results were seen

These were not in the plan. They were run because a result raised a question.

**Where the false detections are.** Offline precision fell as motion grew: 0.997, 0.87
and 0.70 at 0.5, 2 and 4 pixels of motion. Across those 15 recordings there were 182
false detections, and 181 of them had their centre within 8 pixels of the edge of the
field. Counting only detections further inside, precision was 1.00, 1.00 and 0.996.
Motion brings tissue from outside the field into view at the border. I did not check
whether each border detection is a real cell from outside the field or an artifact of
shifting the frame. The fall in precision is at the border in either case. I did not
rerun detection on a cropped field.

**Whether the reference stack limits the depth estimate.** The reference stack averaged
60 frames per plane, two seconds. The idea tested: each plane's image then depends on
which cells fired in those two seconds. Rerunning middle light with 600 frames per
plane:

| Frames per plane | Depth error, 1 s (median, planes) | Depth error, whole session (median, planes) |
|---|---|---|
| 60 | 1.05 | 0.72 |
| 600 | 0.47 | 0.51 |

The live estimate improved clearly. The whole-session estimate improved at the median,
but one of the five seeds was off by 2.4 planes with the longer stack, so its mean got
worse (0.78 to 0.90). With five seeds this supports the idea for the live estimate and
leaves the whole-session estimate open.

## What I take from this

1. **Processing in real time cost little accuracy here.** Motion error was the same.
   Traces agreed at 0.97. The real cost is in time to find cells: 79% after 20 seconds,
   all of them by the end.
2. **The frame itself is cheap; the work beside it is the risk.** Any variant handles a
   512 x 512 frame in under 10 ms at the median. In the 35 main recordings every
   run had a frame over 33 ms and the worst took 7.0 seconds, in a design where the
   merge waits for the search. What the search itself costs is not measured yet.
3. **Rust gave 1.75 times, not 3 times.** Nearly all of the gain came with threads.
4. **Three of my predictions about difficulty were too pessimistic** (faint-light
   detection, faint-light real-time motion, ignoring rotation) **and two were too
   optimistic** (depth placement, the value of separating overlapping cells).
5. **On real data this pipeline is behind Suite2p**, by 0.087 in F1 on one recording,
   and it is slower.

## Limits

- The main results are from simulated recordings. The simulator has photon noise, a
  little read noise, rigid motion, elliptical cells and a smooth background. It has no tissue warping, no slow drift
  in depth, no bleaching and no detector artifacts.
- Motion is rigid, and so is the correction. Real tissue also warps.
- Five seeds per condition, and a seed fixes the cells: the same five sets of cells
  appear at every light and motion level. Intervals over runs show the spread across
  seeds. The intervals in section 4 are over cells pooled across recordings and are too
  narrow. Small differences inside any interval should not be read as findings.
- Only 8 different cells overlapped a neighbor by more than 20%, so prediction 4's first
  clause rests on a very small sample.
- Latency was measured on one laptop processor with four cores, with no camera or
  microscope attached. Times on other hardware will differ.
- The real-data comparison is one recording, half of its frames.
- The streaming pipeline keeps its start-up template for the whole recording.

## Where the numbers come from

Every number in this report is in `results/summary.json` or follows from it by a sum or
a ratio. `livetrace summarize` builds that file from the files under `results/`. The
one exception is the length of the full real recording (3,024 frames), which comes with
the download.

Each result file records the code commit, the processor and the library versions at the
moment it was written. `results/summary.json` counts the runs per commit under
`run_commits`. Thirty of the 35 main recordings come from three early commits. The first
two of them were written seconds after a commit that touched the Rust source, and the
files cannot show which build of the Rust step those two runs had loaded. Two files
(the repeat latency pass and the real-data scores) were written while new scripts were
not yet committed, so their commit id alone does not pin the code.

The five recordings with 4 pixels of motion, the 15 session pairs, the 15 volume
placements and the border check were run again after the corrections below. Thirty-two
of those 35 runs record commit `1c0794e`. Three of the 4-pixel recordings started just
before that commit was made and record the commit before it with uncommitted changes;
the simulator and pipeline code they ran is the code of `1c0794e`.

## Corrections

A review of the code after the first version of this report found six faults. They are
fixed, and the runs they touched were repeated, except the latency run.

- **Session rotation.** A simulated later session turned each cell's long axis the
  opposite way from the tissue. Fixed; all 15 session pairs were rerun. Prediction 8's
  first clause moved from 0.901 (held) to 0.898 (missed). The verdict stays mixed.
- **Motion beyond the search range.** The simulator produced shifts of up to 13 pixels
  while the pipelines search 12. Motion is now capped at 9 pixels. Among the main
  recordings only the five with 4 pixels of motion changed, and they were rerun; I
  checked the other 30 by regenerating their motion, and none reached the cap. With
  the fix the real-time motion error at 4 pixels fell from 0.174 to 0.137, level with
  offline, and the change in section 2 went from 19% to 12.5%. The border check was
  rerun too.
- **Latency with the search on.** No search ran in those rows. The table is withdrawn;
  see section 6.
- **Reuse of result files.** A result file was reused whenever one existed. It is now
  reused only when its settings match and it holds what was asked for, and `--force`
  runs again.
- **The Rust step going missing.** The experiments used the NumPy step without saying
  so when the Rust step was not installed. They now stop. Every stored main recording
  records the Rust step.
- **Frame types.** The Rust step only took 16-bit frames. It now takes any numeric
  type, like the NumPy step.

The 15 volume placements were rerun and came out the same.
