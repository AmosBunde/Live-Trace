import numpy as np
import pytest

from livetrace import metrics, motion, realtime, segment, sim


@pytest.fixture(scope="module")
def rec():
    cfg = sim.SimConfig(height=96, width=96, n_cells=20, n_frames=1200, photons=4.0, seed=5)
    return sim.simulate(cfg)


@pytest.fixture(scope="module")
def offline(rec):
    mc = motion.correct_offline(rec.movie)
    det = segment.detect(mc.corrected)
    return mc, det


def test_detection_finds_most_cells_in_bright_light(rec, offline):
    _, det = offline
    seen = rec.visible > 0.02
    m = metrics.match_footprints(det.comps.dense(), rec.footprints[seen], rec.core[seen])
    assert m.recall >= 0.8 and m.precision >= 0.7


def test_footprints_are_unit_length_and_nonnegative(offline):
    _, det = offline
    for v in det.comps.val:
        assert v.min() >= 0 and abs(np.linalg.norm(v) - 1) < 1e-4


def test_extracted_traces_follow_the_truth(rec, offline):
    mc, det = offline
    seen = rec.visible > 0.02
    m = metrics.match_footprints(det.comps.dense(), rec.footprints[seen], rec.core[seen])
    c, _ = segment.extract(mc.corrected, det.comps)
    corr = metrics.pearson_rows(c[m.found], rec.traces[seen][m.truth])
    assert np.nanmedian(corr) > 0.6


def test_overlap_fraction_is_zero_for_a_lone_cell():
    fp = np.zeros((2, 10, 10), dtype=np.float32)
    fp[0, 1:4, 1:4] = 1
    fp[1, 6:9, 6:9] = 1
    assert np.allclose(metrics.overlap_fraction(fp), 0)
    fp[1, 2:5, 2:5] = 1
    assert metrics.overlap_fraction(fp)[0] > 0.3


def _engines(rec, det, mc, threads=2):
    out = []
    for backend in ("numpy", "rust"):
        e = realtime.make_engine(backend, mc.template, 12, 1.5, threads)
        realtime.load_model(e, det.comps)
        out.append(e)
    return out


def test_rust_step_agrees_with_numpy_step(rec, offline):
    pytest.importorskip("livetrace_rs")
    mc, det = offline
    ref, fast = _engines(rec, det, mc)
    for k in range(0, 200, 7):
        dy0, dx0, c0 = ref.process(rec.movie[k])
        dy1, dx1, c1 = fast.process(rec.movie[k])
        assert abs(dy0 - dy1) < 2e-3 and abs(dx0 - dx1) < 2e-3
        scale = max(1.0, float(np.abs(c0).max()))
        assert np.abs(np.asarray(c0) - np.asarray(c1)).max() / scale < 2e-3
    r0, r1 = ref.take_residual(), np.asarray(fast.take_residual())
    assert np.abs(r0 - r1).max() < 2e-3 * max(1.0, float(np.abs(r0).max()))
    assert np.abs(ref.last_corrected() - np.asarray(fast.last_corrected())).max() < 1e-3


def test_stream_gives_the_same_answer_twice(rec):
    def run():
        s = realtime.Stream(rec.movie[:600], backend="numpy", search_every=150, buffer_frames=300)
        out = s.run(rec.movie[600:])
        s.close()
        return out, list(s.births)

    a, births_a = run()
    b, births_b = run()
    assert births_a == births_b
    assert np.array_equal(np.isnan(a), np.isnan(b))
    assert np.allclose(np.nan_to_num(a), np.nan_to_num(b))


def test_stream_shifts_track_true_motion(rec):
    s = realtime.Stream(rec.movie[:600], backend="numpy", find_new_cells=False)
    s.run(rec.movie[600:])
    assert motion.shift_error(np.asarray(s.shifts), rec.shifts[600:]) < 0.4


def test_rust_step_takes_frames_of_any_type(rec, offline):
    pytest.importorskip("livetrace_rs")
    mc, det = offline
    frame = rec.movie[40]
    answers = []
    for dtype in (np.uint16, np.float32, np.float64, np.int16):
        _, fast = _engines(rec, det, mc)
        dy, dx, c = fast.process(frame.astype(dtype))
        answers.append((dy, dx, np.asarray(c)))
    for dy, dx, c in answers[1:]:
        assert (dy, dx) == answers[0][:2]
        assert np.array_equal(c, answers[0][2])
    with pytest.raises(ValueError):
        fast.process(frame[:-1].astype(np.float32))
    stream = realtime.Stream(rec.movie[:600], backend="rust", find_new_cells=False)
    assert np.isfinite(stream.process(rec.movie[600].astype(np.float32))).all()


def test_stream_counts_its_searches(rec):
    s = realtime.Stream(rec.movie[:600], backend="numpy", search_every=150, buffer_frames=300)
    s.run(rec.movie[600:])
    s.close()
    # The buffer is full at frame 900; searches start at 900 and 1050, each merged 30 later.
    assert (s.searches, s.merges) == (2, 2)
    assert s.frame_kinds.count("submit") == 2 and s.frame_kinds.count("merge") == 2
    assert s.frame_kinds.count("searching") == 2 * 29
    assert len(s.frame_kinds) == len(s.latencies) == 600
