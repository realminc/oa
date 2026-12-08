//! Short-time objective intelligibility (STOI) for waveform comparisons.
//!
//! Port of the Taal et al. reference algorithm as published by pystoi (MIT):
//! resample to 10 kHz, drop clean-silent frames, take a 256/128 STFT at FFT
//! 512, pool |X| into 15 third-octave bands, then correlate 30-frame segments
//! of the normalization-clipped degraded signal against the clean reference.
//! Both waveforms are read back explicitly — the same once-per-evaluation
//! host-observation boundary as [`super::si_sdr`] — and the whole metric runs
//! on the host. The extended-ESTOI variant is deliberately not ported: its
//! row/column normalization injects `randn` noise and is nondeterministic.
//!
//! Reference: C.H. Taal, R.C. Hendriks, R. Heusdens, J. Jensen, "An Algorithm
//! for Intelligibility Prediction of Time-Frequency Weighted Noisy Speech",
//! IEEE TASLP 2011.

use std::sync::OnceLock;

use crate::{DType, Error, Matrix, Result};

const FS: u32 = 10_000;
const N_FRAME: usize = 256;
const NFFT: usize = 512;
const HOP: usize = N_FRAME / 2;
const BANDS: usize = 15;
const MIN_FREQ: f64 = 150.0;
const SEGMENT: usize = 30;
const DYN_RANGE_DB: f64 = 40.0;
/// `1 + 10^(-BETA/20)` at BETA = -15 dB, the degradation clip bound.
const CLIP_FACTOR: f64 = 6.623413251903491;
const EPS: f64 = f64::EPSILON;

/// Compute the short-time objective intelligibility of `estimate` against
/// `reference`, as a correlation in roughly `[-1, 1]` (higher is better).
///
/// `estimate` is the degraded/enhanced waveform, `reference` the clean one;
/// both must be same-shape FP32 vectors sampled at `sample_rate`. Inputs
/// shorter than one 256-sample analysis frame, or left with fewer than 30
/// frames after silent-frame removal, cannot support the metric: silent
/// inputs are rejected, and too-short inputs return `1e-5` like pystoi.
///
/// # Errors
///
/// Returns an error when the inputs are not same-shape nonempty FP32 vectors,
/// have different Runtime owners, `sample_rate` is zero, the reference is
/// silent, or readback fails.
pub fn stoi(estimate: &Matrix, reference: &Matrix, sample_rate: u32) -> Result<f32> {
	if estimate.dtype() != DType::F32
		|| reference.dtype() != DType::F32
		|| estimate.shape() != reference.shape()
		|| estimate.num_elements() == 0
	{
		return Err(Error::invalid_argument(
			"ml stoi requires nonempty same-shape FP32 vectors",
		));
	}
	if !estimate.runtime().same_as(reference.runtime()) {
		return Err(Error::invalid_argument(
			"ml stoi requires same-runtime inputs",
		));
	}
	if sample_rate == 0 {
		return Err(Error::invalid_argument(
			"ml stoi requires a nonzero sample rate",
		));
	}
	let mut x: Vec<f64> = reference.read_f32()?.iter().map(|&v| v as f64).collect();
	let mut y: Vec<f64> = estimate.read_f32()?.iter().map(|&v| v as f64).collect();
	if x.iter().all(|&v| v == 0.0) {
		return Err(Error::invalid_argument(
			"ml stoi requires a reference with nonzero energy",
		));
	}
	if x.len() < N_FRAME {
		return Ok(1e-5);
	}
	if sample_rate != FS {
		x = resample_poly(&x, FS as usize, sample_rate as usize);
		y = resample_poly(&y, FS as usize, sample_rate as usize);
	}
	let (x, y) = remove_silent_frames(&x, &y)?;
	if x.len() < N_FRAME {
		return Ok(1e-5);
	}
	let x_tob = third_octave_bands(&stft_pow(&x));
	if x_tob[0].len() < SEGMENT {
		return Ok(1e-5);
	}
	let y_tob = third_octave_bands(&stft_pow(&y));

	// For each 30-frame segment and band: scale y to x's norm, clip at
	// x·(1+10^(15/20)), de-mean, normalize, and accumulate the correlation.
	let segments = x_tob[0].len() - SEGMENT + 1;
	let mut d = 0.0f64;
	for m in 0..segments {
		for band in 0..BANDS {
			let xs = &x_tob[band][m..m + SEGMENT];
			let ys = &y_tob[band][m..m + SEGMENT];
			let xn = xs.iter().map(|v| v * v).sum::<f64>().sqrt();
			let yn = ys.iter().map(|v| v * v).sum::<f64>().sqrt();
			let alpha = xn / (yn + EPS);
			let mut xs_c = [0.0f64; SEGMENT];
			let mut ys_c = [0.0f64; SEGMENT];
			let mut x_mean = 0.0f64;
			let mut y_mean = 0.0f64;
			for i in 0..SEGMENT {
				ys_c[i] = (alpha * ys[i]).min(xs[i] * CLIP_FACTOR);
				xs_c[i] = xs[i];
				x_mean += xs_c[i];
				y_mean += ys_c[i];
			}
			x_mean /= SEGMENT as f64;
			y_mean /= SEGMENT as f64;
			let mut x_norm = 0.0f64;
			let mut y_norm = 0.0f64;
			for i in 0..SEGMENT {
				xs_c[i] -= x_mean;
				ys_c[i] -= y_mean;
				x_norm += xs_c[i] * xs_c[i];
				y_norm += ys_c[i] * ys_c[i];
			}
			x_norm = x_norm.sqrt() + EPS;
			y_norm = y_norm.sqrt() + EPS;
			for i in 0..SEGMENT {
				d += (xs_c[i] / x_norm) * (ys_c[i] / y_norm);
			}
		}
	}
	Ok((d / (segments * BANDS) as f64) as f32)
}

/// `np.hanning(len + 2)[1:-1]` — symmetric Hann without the zero endpoints.
fn hann(len: usize) -> Vec<f64> {
	(0..len)
		.map(|i| 0.5 - 0.5 * ((i + 1) as f64 * 2.0 * std::f64::consts::PI / (len + 1) as f64).cos())
		.collect()
}

/// `np.gcd` for the resample ratio reduction.
fn gcd(mut a: usize, mut b: usize) -> usize {
	while b != 0 {
		(a, b) = (b, a % b);
	}
	a
}

/// Modified Bessel function I₀, series expansion (converges fast for β ≈ 5.7).
fn i0(x: f64) -> f64 {
	let half = x / 2.0;
	let (mut sum, mut term) = (1.0, 1.0);
	for k in 1..30 {
		term *= (half / k as f64) * (half / k as f64);
		sum += term;
		if term < 1e-20 * sum {
			break;
		}
	}
	sum
}

/// Kaiser-windowed-sinc polyphase filter, ported from pystoi's
/// `utils._resample_window_oct` (Octave `resample` convention).
fn resample_window(up: usize, down: usize) -> Vec<f64> {
	let g = gcd(up, down);
	let (p, q) = (up / g, down / g);
	let rejection_db = 60.0;
	let cutoff = 1.0 / (2.0 * p.max(q) as f64);
	let rolloff = cutoff / 10.0;
	let l = ((rejection_db - 8.0) / (28.714 * rolloff)).ceil() as usize;
	let beta = if rejection_db > 50.0 {
		0.1102 * (rejection_db - 8.7)
	} else if rejection_db >= 21.0 {
		0.5842 * (rejection_db - 21.0).powf(0.4) + 0.07886 * (rejection_db - 21.0)
	} else {
		0.0
	};
	let p = p as f64;
	let mut h = Vec::with_capacity(2 * l + 1);
	let mut sum = 0.0;
	for i in 0..(2 * l + 1) {
		let t = i as f64 - l as f64;
		let arg = 2.0 * cutoff * t;
		let sinc = if arg == 0.0 {
			1.0
		} else {
			(std::f64::consts::PI * arg).sin() / (std::f64::consts::PI * arg)
		};
		let ratio = t / l as f64;
		let kaiser = i0(beta * (1.0 - ratio * ratio).max(0.0).sqrt()) / i0(beta);
		let tap = kaiser * 2.0 * p * cutoff * sinc;
		sum += tap;
		h.push(tap);
	}
	for tap in &mut h {
		*tap /= sum;
	}
	h
}

/// `scipy.signal.resample_poly(x, up, down, window=<octave kaiser-sinc>)`.
///
/// Upsamples by `up`, convolves with `up`-scaled zero-phase filter, decimates
/// by `down`, and keeps `ceil(len·up/down)` samples starting at the
/// group-delay-compensated index `k0` — scipy's `n_pre_remove` slicing in
/// original-tap space, verified against scipy 1.18 to ~2e-15.
fn resample_poly(x: &[f64], up: usize, down: usize) -> Vec<f64> {
	let g = gcd(up, down);
	let (up, down) = (up / g, down / g);
	if up == 1 && down == 1 {
		return x.to_vec();
	}
	let h = resample_window(up, down);
	let h_len = h.len();
	let half_len = (h_len - 1) / 2;
	// scipy pads `down - half_len % down` zeros before the filter so the
	// first kept output sits at the filter midpoint, then keeps
	// `n_pre_remove..n_pre_remove + n_out` of the decimated convolution.
	let n_pre_pad = down - half_len % down;
	let n_pre_remove = (half_len + n_pre_pad) / down;
	let k0 = n_pre_remove * down - n_pre_pad;
	let n_out = (x.len() * up).div_ceil(down);
	let mut out = Vec::with_capacity(n_out);
	for i in 0..n_out {
		let k = k0 + down * i;
		let n_min = (k + 1).saturating_sub(h_len).div_ceil(up);
		let n_max = (k / up).min(x.len() - 1);
		let mut acc = 0.0;
		for n in n_min..=n_max {
			acc += x[n] * h[k - n * up];
		}
		out.push(acc * up as f64);
	}
	out
}

/// `utils._overlap_and_add` — refolds kept frames into a contiguous signal.
fn overlap_and_add(frames: &[Vec<f64>], hop: usize) -> Vec<f64> {
	let num_frames = frames.len();
	let framelen = frames[0].len();
	let segments = framelen.div_ceil(hop);
	let rows = num_frames + segments;
	let cols = segments * hop;
	let mut signal = vec![vec![0.0; cols]; rows];
	for (r, frame) in frames.iter().enumerate() {
		signal[r][..framelen].copy_from_slice(frame);
	}
	// Transpose-reshape bookkeeping: kept flat row j maps to (s, r) =
	// (j / rows, j % rows) of the padded frames and accumulates into output
	// row j % (rows - 1) — the diagonal wrap that performs the overlap-add.
	let mut out = vec![0.0; (rows - 1) * hop];
	for j in 0..segments * (rows - 1) {
		let (s, r) = (j / rows, j % rows);
		let r_new = j % (rows - 1);
		for (h, out) in out[r_new * hop..(r_new + 1) * hop].iter_mut().enumerate() {
			*out += signal[r][s * hop + h];
		}
	}
	out.truncate((num_frames - 1) * hop + framelen);
	out
}

/// `utils.remove_silent_frames`: drop frames whose clean energy is more than
/// `DYN_RANGE_DB` below the maximum, based solely on the clean signal.
fn remove_silent_frames(x: &[f64], y: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
	if x.len() < N_FRAME {
		return Err(Error::invalid_argument(
			"ml stoi requires at least one 256-sample analysis frame",
		));
	}
	let w = hann(N_FRAME);
	let count = x.len().saturating_sub(N_FRAME).div_ceil(HOP);
	let mut x_frames = Vec::with_capacity(count);
	let mut y_frames = Vec::with_capacity(count);
	let mut energies = Vec::with_capacity(count);
	for i in 0..count {
		let base = i * HOP;
		let xf: Vec<f64> = (0..N_FRAME).map(|n| w[n] * x[base + n]).collect();
		let yf: Vec<f64> = (0..N_FRAME).map(|n| w[n] * y[base + n]).collect();
		energies.push(20.0 * (xf.iter().map(|v| v * v).sum::<f64>().sqrt() + EPS).log10());
		x_frames.push(xf);
		y_frames.push(yf);
	}
	let max_energy = energies
		.iter()
		.copied()
		.reduce(f64::max)
		.unwrap_or(f64::NEG_INFINITY);
	let mut kept_x = Vec::new();
	let mut kept_y = Vec::new();
	for i in 0..count {
		if max_energy - DYN_RANGE_DB - energies[i] < 0.0 {
			kept_x.push(std::mem::take(&mut x_frames[i]));
			kept_y.push(std::mem::take(&mut y_frames[i]));
		}
	}
	if kept_x.is_empty() {
		return Err(Error::invalid_argument(
			"ml stoi requires a reference above the silent-frame threshold",
		));
	}
	Ok((overlap_and_add(&kept_x, HOP), overlap_and_add(&kept_y, HOP)))
}

/// In-place radix-2 FFT over interleaved `re`/`im` arrays of length 512.
fn fft512(re: &mut [f64; NFFT], im: &mut [f64; NFFT]) {
	for i in 1..NFFT {
		let j = i.reverse_bits() >> (usize::BITS - NFFT.trailing_zeros());
		if j > i {
			re.swap(i, j);
			im.swap(i, j);
		}
	}
	let mut len = 2;
	while len <= NFFT {
		let ang = -2.0 * std::f64::consts::PI / len as f64;
		for i in (0..NFFT).step_by(len) {
			for k in 0..len / 2 {
				let (wr, wi) = ((ang * k as f64).cos(), (ang * k as f64).sin());
				let (a, b) = (i + k, i + k + len / 2);
				let (tr, ti) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
				re[b] = re[a] - tr;
				im[b] = im[a] - ti;
				re[a] += tr;
				im[a] += ti;
			}
		}
		len *= 2;
	}
}

/// `utils.stft` per-signal |X|² spectrogram: Hann(256) frames at hop 128,
/// zero-padded rFFT at 512, returning `[frames][257]` power bins.
fn stft_pow(x: &[f64]) -> Vec<Vec<f64>> {
	let w = hann(N_FRAME);
	let count = x.len().saturating_sub(N_FRAME).div_ceil(HOP);
	let mut out = Vec::with_capacity(count);
	for i in 0..count {
		let base = i * HOP;
		let mut re = [0.0f64; NFFT];
		let mut im = [0.0f64; NFFT];
		for (n, re) in re[..N_FRAME].iter_mut().enumerate() {
			*re = w[n] * x[base + n];
		}
		fft512(&mut re, &mut im);
		out.push(
			(0..=NFFT / 2)
				.map(|b| re[b] * re[b] + im[b] * im[b])
				.collect(),
		);
	}
	out
}

/// `utils.thirdoct` octave-band matrix, `BANDS × 257`, built once per process.
fn obm() -> &'static [[f64; NFFT / 2 + 1]; BANDS] {
	static OBM: OnceLock<[[f64; NFFT / 2 + 1]; BANDS]> = OnceLock::new();
	OBM.get_or_init(|| {
		let mut obm = [[0.0; NFFT / 2 + 1]; BANDS];
		for (k, band) in obm.iter_mut().enumerate() {
			let k = k as f64;
			let freq_low = MIN_FREQ * 2f64.powf((2.0 * k - 1.0) / 6.0);
			let freq_high = MIN_FREQ * 2f64.powf((2.0 * k + 1.0) / 6.0);
			let hz = |b: usize| b as f64 * FS as f64 / NFFT as f64;
			let nearest = |freq: f64| {
				(0..=NFFT / 2)
					.min_by(|&a, &b| (hz(a) - freq).abs().total_cmp(&(hz(b) - freq).abs()))
					.unwrap_or(0)
			};
			let (fl, fh) = (nearest(freq_low), nearest(freq_high));
			for bin in &mut band[fl..fh] {
				*bin = 1.0;
			}
		}
		obm
	})
}

/// `sqrt(OBM @ |X|²)` — per-band pooled energies, `[15][frames]`.
fn third_octave_bands(pow: &[Vec<f64>]) -> Vec<Vec<f64>> {
	let obm = obm();
	let mut out = vec![vec![0.0; pow.len()]; BANDS];
	for (band, out) in out.iter_mut().enumerate() {
		for (m, out) in out.iter_mut().enumerate() {
			let mut acc = 0.0;
			for (b, weight) in obm[band].iter().enumerate() {
				if *weight != 0.0 {
					acc += pow[m][b];
				}
			}
			*out = acc.sqrt();
		}
	}
	out
}
