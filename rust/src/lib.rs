//! The per-frame step of the streaming pipeline.
//!
//! For each frame: estimate its shift against a template by cross-correlation in the
//! Fourier domain, undo the shift with bilinear interpolation, and solve for every
//! cell's brightness against the fixed footprints. What the footprints do not explain
//! is accumulated so that Python can look for new cells in it.
//!
//! The arithmetic mirrors `livetrace.realtime.NumpyEngine` step for step. A test in the
//! Python suite requires the two to agree.

// PyO3's generated wrappers trip this lint on every method that returns PyResult.
#![allow(clippy::useless_conversion)]

use numpy::{
    AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArrayLike2, PyArrayMethods,
    PyReadonlyArray1, PyReadonlyArray2,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

struct Plans {
    row_fwd: Arc<dyn Fft<f32>>,
    col_fwd: Arc<dyn Fft<f32>>,
    row_inv: Arc<dyn Fft<f32>>,
    col_inv: Arc<dyn Fft<f32>>,
}

/// Two-dimensional FFT in place: every row, then every column.
fn fft2(
    buf: &mut [Complex32],
    scratch: &mut [Complex32],
    h: usize,
    w: usize,
    row: &Arc<dyn Fft<f32>>,
    col: &Arc<dyn Fft<f32>>,
) {
    buf.par_chunks_mut(w).for_each(|r| row.process(r));
    {
        let src: &[Complex32] = buf;
        scratch
            .par_chunks_mut(h)
            .enumerate()
            .for_each(|(x, column)| {
                for (y, v) in column.iter_mut().enumerate() {
                    *v = src[y * w + x];
                }
                col.process(column);
            });
    }
    let src: &[Complex32] = scratch;
    buf.par_chunks_mut(w).enumerate().for_each(|(y, r)| {
        for (x, v) in r.iter_mut().enumerate() {
            *v = src[x * h + y];
        }
    });
}

fn parabola(left: f32, mid: f32, right: f32) -> f32 {
    let denom = left - 2.0 * mid + right;
    if denom >= 0.0 {
        return 0.0;
    }
    (0.5 * (left - right) / denom).clamp(-0.5, 0.5)
}

fn fftfreq(n: usize, k: usize) -> f32 {
    let k = k as isize;
    let n_i = n as isize;
    let signed = if k < (n_i + 1) / 2 { k } else { k - n_i };
    signed as f32 / n as f32
}

#[pyclass]
struct Engine {
    h: usize,
    w: usize,
    max_shift: usize,
    plans: Plans,
    tconj: Vec<Complex32>,
    base: Vec<f32>,
    indptr: Vec<usize>,
    indices: Vec<u32>,
    values: Vec<f32>,
    npil: Vec<f32>,
    ginv: Vec<f32>,
    n: usize,
    spec: Vec<Complex32>,
    scratch: Vec<Complex32>,
    corrected: Vec<f32>,
    resid_acc: Vec<f32>,
    resid_count: u32,
    keep_residual: bool,
    pool: rayon::ThreadPool,
}

impl Engine {
    fn step(&mut self, frame: &[f32]) -> (f32, f32, Vec<f32>) {
        let (h, w, m) = (self.h, self.w, self.max_shift);
        let p = h * w;

        // 1. Cross-correlate with the template.
        let mean = frame.iter().map(|&v| v as f64).sum::<f64>() / p as f64;
        let mean = mean as f32;
        let (spec, scratch, plans, tconj) =
            (&mut self.spec, &mut self.scratch, &self.plans, &self.tconj);
        self.pool.install(|| {
            spec.par_iter_mut()
                .zip(frame.par_iter())
                .for_each(|(s, &v)| *s = Complex32::new(v - mean, 0.0));
            fft2(spec, scratch, h, w, &plans.row_fwd, &plans.col_fwd);
            spec.par_iter_mut()
                .zip(tconj.par_iter())
                .for_each(|(s, t)| *s *= *t);
            fft2(spec, scratch, h, w, &plans.row_inv, &plans.col_inv);
        });

        // 2. Peak within the search range, refined with a parabola on each axis.
        let side = 2 * m + 1;
        let at = |iy: usize, ix: usize| -> f32 {
            let y = (iy + h - m) % h;
            let x = (ix + w - m) % w;
            self.spec[y * w + x].re
        };
        let (mut best, mut by, mut bx) = (f32::NEG_INFINITY, 0usize, 0usize);
        for iy in 0..side {
            for ix in 0..side {
                let v = at(iy, ix);
                if v > best {
                    best = v;
                    by = iy;
                    bx = ix;
                }
            }
        }
        let mut dy = by as f32 - m as f32;
        let mut dx = bx as f32 - m as f32;
        if by > 0 && by < 2 * m {
            dy += parabola(at(by - 1, bx), best, at(by + 1, bx));
        }
        if bx > 0 && bx < 2 * m {
            dx += parabola(at(by, bx - 1), best, at(by, bx + 1));
        }

        // 3. Undo the shift: out(x) = frame(x + shift), bilinear, edges clamped.
        let xs: Vec<(usize, f32)> = (0..w)
            .map(|j| {
                let x = (j as f32 + dx).clamp(0.0, (w - 1) as f32);
                let x0 = (x.floor() as usize).min(w - 2);
                (x0, x - x0 as f32)
            })
            .collect();
        let corrected = &mut self.corrected;
        self.pool.install(|| {
            corrected
                .par_chunks_mut(w)
                .enumerate()
                .for_each(|(i, out)| {
                    let y = (i as f32 + dy).clamp(0.0, (h - 1) as f32);
                    let y0 = (y.floor() as usize).min(h - 2);
                    let wy = y - y0 as f32;
                    let top = &frame[y0 * w..(y0 + 1) * w];
                    let bot = &frame[(y0 + 1) * w..(y0 + 2) * w];
                    for (j, o) in out.iter_mut().enumerate() {
                        let (x0, wx) = xs[j];
                        let t = top[x0] * (1.0 - wx) + top[x0 + 1] * wx;
                        let b = bot[x0] * (1.0 - wx) + bot[x0 + 1] * wx;
                        *o = t * (1.0 - wy) + b * wy;
                    }
                });
        });

        // 4. Solve for the traces: c = Ginv * (A * (frame - base)).
        let n_cells = self.indptr.len().saturating_sub(1);
        let mut v = vec![0f32; self.n];
        for (k, vk) in v.iter_mut().enumerate().take(n_cells) {
            let mut acc = 0f32;
            for q in self.indptr[k]..self.indptr[k + 1] {
                let pix = self.indices[q] as usize;
                acc += self.values[q] * (self.corrected[pix] - self.base[pix]);
            }
            *vk = acc;
        }
        let has_npil = !self.npil.is_empty();
        if has_npil {
            let (corr, base, npil) = (&self.corrected, &self.base, &self.npil);
            let s: f64 = self.pool.install(|| {
                corr.par_iter()
                    .zip(base.par_iter())
                    .zip(npil.par_iter())
                    .map(|((&c, &b), &a)| (a * (c - b)) as f64)
                    .sum()
            });
            v[n_cells] = s as f32;
        }
        let mut c = vec![0f32; self.n];
        for (i, ci) in c.iter_mut().enumerate() {
            let row = &self.ginv[i * self.n..(i + 1) * self.n];
            *ci = row.iter().zip(v.iter()).map(|(&g, &x)| g * x).sum();
        }

        // 5. Keep what the model does not explain.
        if self.keep_residual {
            let c_np = if has_npil { c[n_cells] } else { 0.0 };
            let (corr, base, npil) = (&self.corrected, &self.base, &self.npil);
            let acc = &mut self.resid_acc;
            self.pool.install(|| {
                acc.par_iter_mut().enumerate().for_each(|(i, r)| {
                    let a = if has_npil { npil[i] } else { 0.0 };
                    *r += corr[i] - base[i] - c_np * a;
                });
            });
            for (k, &ck) in c.iter().enumerate().take(n_cells) {
                for q in self.indptr[k]..self.indptr[k + 1] {
                    self.resid_acc[self.indices[q] as usize] -= ck * self.values[q];
                }
            }
            self.resid_count += 1;
        }
        (dy, dx, c)
    }
}

#[pymethods]
impl Engine {
    #[new]
    #[pyo3(signature = (template, max_shift, sigma, threads, keep_residual=true))]
    fn new(
        template: PyReadonlyArray2<f32>,
        max_shift: usize,
        sigma: f32,
        threads: usize,
        keep_residual: bool,
    ) -> PyResult<Self> {
        let t = template.as_array();
        let (h, w) = (t.shape()[0], t.shape()[1]);
        if h < 2 * max_shift + 2 || w < 2 * max_shift + 2 {
            return Err(PyValueError::new_err(
                "frame too small for the search range",
            ));
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads.max(1))
            .build()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut planner = FftPlanner::<f32>::new();
        let plans = Plans {
            row_fwd: planner.plan_fft_forward(w),
            col_fwd: planner.plan_fft_forward(h),
            row_inv: planner.plan_fft_inverse(w),
            col_inv: planner.plan_fft_inverse(h),
        };
        let p = h * w;
        let mean = t.iter().map(|&v| v as f64).sum::<f64>() / p as f64;
        let mut tconj: Vec<Complex32> = t
            .iter()
            .map(|&v| Complex32::new(v - mean as f32, 0.0))
            .collect();
        let mut scratch = vec![Complex32::new(0.0, 0.0); p];
        pool.install(|| {
            fft2(
                &mut tconj,
                &mut scratch,
                h,
                w,
                &plans.row_fwd,
                &plans.col_fwd,
            )
        });
        let k = 2.0 * (std::f32::consts::PI * sigma).powi(2);
        for y in 0..h {
            let fy = fftfreq(h, y);
            for x in 0..w {
                let fx = fftfreq(w, x);
                let g = (-k * (fy * fy + fx * fx)).exp();
                tconj[y * w + x] = tconj[y * w + x].conj() * (g * g);
            }
        }
        Ok(Engine {
            h,
            w,
            max_shift,
            plans,
            tconj,
            base: vec![0.0; p],
            indptr: vec![0],
            indices: vec![],
            values: vec![],
            npil: vec![],
            ginv: vec![],
            n: 0,
            spec: vec![Complex32::new(0.0, 0.0); p],
            scratch,
            corrected: vec![0.0; p],
            resid_acc: vec![0.0; p],
            resid_count: 0,
            keep_residual,
            pool,
        })
    }

    /// Replace the footprints. `npil` may be empty. `ginv` is (n, n) with the neuropil last.
    fn set_model(
        &mut self,
        base: PyReadonlyArray1<f32>,
        indptr: PyReadonlyArray1<i64>,
        indices: PyReadonlyArray1<i64>,
        values: PyReadonlyArray1<f32>,
        npil: PyReadonlyArray1<f32>,
        ginv: PyReadonlyArray2<f32>,
    ) -> PyResult<()> {
        let p = self.h * self.w;
        let base = base.as_slice()?;
        let npil = npil.as_slice()?;
        if base.len() != p || !(npil.is_empty() || npil.len() == p) {
            return Err(PyValueError::new_err("base or neuropil has the wrong size"));
        }
        let indptr: Vec<usize> = indptr.as_slice()?.iter().map(|&v| v as usize).collect();
        let indices: Vec<u32> = indices.as_slice()?.iter().map(|&v| v as u32).collect();
        let values = values.as_slice()?.to_vec();
        let n = indptr.len() - 1 + usize::from(!npil.is_empty());
        let g = ginv.as_array();
        if g.shape() != [n, n] {
            return Err(PyValueError::new_err("ginv has the wrong shape"));
        }
        if indices.iter().any(|&i| i as usize >= p) || *indptr.last().unwrap() != indices.len() {
            return Err(PyValueError::new_err("footprint indices out of range"));
        }
        self.base = base.to_vec();
        self.npil = npil.to_vec();
        self.indptr = indptr;
        self.indices = indices;
        self.values = values;
        self.ginv = g.iter().copied().collect();
        self.n = n;
        Ok(())
    }

    /// Register one frame and read its traces. Returns (dy, dx, traces).
    ///
    /// The frame may have any numeric type, as with the NumPy step. Camera frames
    /// (uint16) are read directly; anything else is converted to float32 first.
    fn process<'py>(
        &mut self,
        py: Python<'py>,
        frame: &Bound<'py, PyAny>,
    ) -> PyResult<(f32, f32, Bound<'py, PyArray1<f32>>)> {
        let shape = [self.h, self.w];
        let wrong = || PyValueError::new_err("frame has the wrong shape");
        let data: Vec<f32> = if let Ok(counts) = frame.downcast::<PyArray2<u16>>() {
            let counts = counts.try_readonly()?;
            let a = counts.as_array();
            if a.shape() != shape {
                return Err(wrong());
            }
            a.iter().map(|&v| v as f32).collect()
        } else {
            let other: PyArrayLike2<'py, f32, AllowTypeChange> = frame.extract()?;
            let a = other.as_array();
            if a.shape() != shape {
                return Err(wrong());
            }
            a.iter().copied().collect()
        };
        let (dy, dx, c) = py.allow_threads(|| self.step(&data));
        Ok((dy, dx, c.into_pyarray_bound(py)))
    }

    /// Mean of the unexplained remainder since the last call. Resets the accumulator.
    fn take_residual<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        let n = self.resid_count.max(1) as f32;
        let out: Vec<f32> = self.resid_acc.iter().map(|&v| v / n).collect();
        self.resid_acc.iter_mut().for_each(|v| *v = 0.0);
        self.resid_count = 0;
        out.into_pyarray_bound(py)
    }

    /// The last frame after motion correction.
    fn last_corrected<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let arr = self.corrected.clone().into_pyarray_bound(py);
        arr.reshape([self.h, self.w])
    }

    #[getter]
    fn threads(&self) -> usize {
        self.pool.current_num_threads()
    }
}

#[pymodule]
fn livetrace_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Engine>()?;
    Ok(())
}
