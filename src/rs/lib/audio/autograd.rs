//! Thread-local gradient-node registry for audio operations.
//!
//! Mirrors `crate::matrix::autograd`: audio operations record saved state as
//! [`GradNodeAudio`] values into whichever observer the active gradient tape
//! installed, so the audio domain stays independent of the ML tape owner.

use std::{cell::RefCell, marker::PhantomData, rc::Rc};

use crate::{Error, Matrix, Result};

use super::StftWindow;

/// Saved state for one recorded audio operation's backward pass.
pub(crate) enum GradNodeAudio {
	/// `stft_complex`: backward applies the exact Hermitian adjoint via the
	/// unscaled inverse FFT and windowed overlap-add into the input extent.
	StftComplex {
		input: Matrix,
		output_id: u64,
		fft_size: u32,
		hop_size: u32,
		win_size: u32,
		window: StftWindow,
		center: bool,
	},
	/// `istft`: backward divides by the exact overlap-add window-squared norm,
	/// applies the analysis FFT, and scales bins by the real-input Hermitian
	/// adjoint weights (`1/N` on DC/Nyquist real, `0` on DC/Nyquist imaginary,
	/// `2/N` on interior bins).
	Istft {
		input: Matrix,
		output_id: u64,
		fft_size: u32,
		hop_size: u32,
		win_size: u32,
		window: StftWindow,
		center: bool,
		sample_rate: u32,
	},
}

type Recorder = Rc<dyn Fn(GradNodeAudio) -> Result<()>>;

thread_local! {
	static RECORDERS: RefCell<Vec<Recorder>> = const { RefCell::new(Vec::new()) };
}

/// Selection of one thread-local observer, removed exactly when dropped.
pub(crate) struct RecordingSelection {
	recorder: Recorder,
	_not_send_sync: PhantomData<Rc<()>>,
}

pub(crate) fn select(record: impl Fn(GradNodeAudio) -> Result<()> + 'static) -> RecordingSelection {
	let recorder: Recorder = Rc::new(record);
	RECORDERS.with(|recorders| recorders.borrow_mut().push(recorder.clone()));
	RecordingSelection {
		recorder,
		_not_send_sync: PhantomData,
	}
}

pub(crate) fn record(node: GradNodeAudio) -> Result<()> {
	let recorder = RECORDERS.with(|recorders| recorders.borrow().last().cloned());
	if let Some(recorder) = recorder {
		return recorder(node);
	}
	Ok(())
}

/// Compute the input gradient for one recorded audio node.
pub(crate) fn backward(node: &GradNodeAudio, output_gradient: &Matrix) -> Result<(u64, Matrix)> {
	match node {
		GradNodeAudio::StftComplex {
			input,
			output_id: _,
			fft_size,
			hop_size,
			win_size,
			window,
			center,
		} => {
			let gradient = super::transform::stft_complex_backward(
				output_gradient,
				input,
				super::StftConfig {
					fft_size: *fft_size,
					hop_size: *hop_size,
					win_size: *win_size,
					window: *window,
					center: *center,
				},
			)?;
			Ok((input.value_id(), gradient))
		}
		GradNodeAudio::Istft {
			input,
			output_id: _,
			fft_size,
			hop_size,
			win_size,
			window,
			center,
			sample_rate,
		} => {
			let frames = u32::try_from(input.shape()[1])
				.map_err(|_| Error::out_of_range("audio::istft_backward frames exceed u32"))?;
			let gradient = super::transform::istft_backward(
				output_gradient,
				frames,
				super::IstftConfig {
					fft_size: *fft_size,
					hop_size: *hop_size,
					win_size: *win_size,
					window: *window,
					center: *center,
					sample_rate: *sample_rate,
				},
			)?;
			Ok((input.value_id(), gradient))
		}
	}
}

impl Drop for RecordingSelection {
	fn drop(&mut self) {
		RECORDERS.with(|recorders| {
			recorders
				.borrow_mut()
				.retain(|candidate| !Rc::ptr_eq(candidate, &self.recorder));
		});
	}
}
