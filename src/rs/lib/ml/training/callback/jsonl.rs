//! Append-only one-object-per-line JSON training log.
//!
//! Follows the [`CsvLoggerCallback`] lifecycle: file creation, writes, and
//! close-time flushing happen only at explicit callback boundaries. The file
//! is opened in append mode so a resumed run continues the same history; each
//! line carries its own `epoch`/`step` cursor. `Drop` does not hide an I/O
//! failure.

use std::{
	fs::{File, OpenOptions},
	io::Write,
	path::PathBuf,
};

use crate::{Error, Result};

use super::super::{TrainingCallback, TrainingCallbackContext, TrainingControl};

const FLUSH_THRESHOLD: usize = 64 * 1024;

/// Buffered JSONL logger streaming per-step scalars and every committed metric
/// from the shared training history bus into `var/metrics/` files.
///
/// Step lines carry the completed-step loss, wall and device step timing,
/// throughput rates, and every named [`crate::ml::StepScalar`] the record
/// closure emitted. Metric lines mirror the committed training-history bus
/// without re-deriving any value.
pub struct JsonlLoggerCallback {
	path: PathBuf,
	file: Option<File>,
	buffer: Vec<u8>,
	written_committed: usize,
}

impl JsonlLoggerCallback {
	/// Construct a logger that appends to `path` when training begins.
	pub fn new(path: impl Into<PathBuf>) -> Self {
		Self {
			path: path.into(),
			file: None,
			buffer: Vec::with_capacity(FLUSH_THRESHOLD),
			written_committed: 0,
		}
	}

	fn begin(&mut self) -> Result<()> {
		if let Some(parent) = self
			.path
			.parent()
			.filter(|parent| !parent.as_os_str().is_empty())
		{
			std::fs::create_dir_all(parent)
				.map_err(|error| Error::io("create metrics directory", error))?;
		}
		self.file = Some(
			OpenOptions::new()
				.create(true)
				.append(true)
				.open(&self.path)
				.map_err(|error| Error::io("open metrics JSONL", error))?,
		);
		Ok(())
	}

	fn append_step(&mut self, context: &TrainingCallbackContext<'_>) -> Result<()> {
		let snapshot = context.snapshot();
		let config = context.config();
		let loss = snapshot.last_loss().unwrap_or(f32::NAN);
		let gpu_ms = snapshot
			.last_gpu_time()
			.map_or(f64::NAN, |duration| duration.as_secs_f64() * 1000.0);
		let mut line = format!(
			concat!(
				"{{\"type\":\"step\",\"epoch\":{},\"step\":{},\"loss\":{},",
				"\"gpu_ms\":{},\"wall_ms_per_step\":{},",
				"\"wall_samples_per_second\":{},\"gpu_samples_per_second\":{},",
				"\"wall_units_per_second\":{},\"gpu_units_per_second\":{},",
				"\"wall_source_units_per_second\":{},\"gpu_source_units_per_second\":{}"
			),
			snapshot.epoch(),
			snapshot.step_count(),
			json_number(loss as f64),
			json_number(gpu_ms),
			json_number(snapshot.wall_ms_per_step()),
			json_number(snapshot.wall_samples_per_second()),
			json_number(snapshot.gpu_samples_per_second()),
			json_number(snapshot.wall_units_per_second()),
			json_number(snapshot.gpu_units_per_second()),
			json_number(snapshot.wall_source_units_per_second()),
			json_number(snapshot.gpu_source_units_per_second()),
		);
		for (name, value) in context.step_scalars() {
			line.push_str(&format!(
				",{}:{}",
				json_string(name),
				json_number(f64::from(*value))
			));
		}
		line.push_str(&format!(
			",\"batch_size\":{},\"sequence_length\":{},\"sequence_unit\":{},\"source_unit\":{}}}\n",
			config.batch_size,
			config.sequence_length,
			json_string(&config.sequence_unit),
			json_string(&config.source_unit),
		));
		self.buffer.extend_from_slice(line.as_bytes());
		if self.buffer.len() >= FLUSH_THRESHOLD {
			self.flush()?;
		}
		Ok(())
	}

	fn append_epoch(&mut self, context: &TrainingCallbackContext<'_>) -> Result<()> {
		let snapshot = context.snapshot();
		let line = format!(
			"{{\"type\":\"epoch_end\",\"epoch\":{},\"step\":{},\"epoch_mean_loss\":{},\"epoch_elapsed_seconds\":{}}}\n",
			snapshot.epoch(),
			snapshot.step_count(),
			json_number(snapshot.epoch_mean_loss()),
			json_number(snapshot.epoch_elapsed().as_secs_f64()),
		);
		self.buffer.extend_from_slice(line.as_bytes());
		Ok(())
	}

	fn append_train_end(&mut self, context: &TrainingCallbackContext<'_>) -> Result<()> {
		let snapshot = context.snapshot();
		let line = format!(
			"{{\"type\":\"train_end\",\"steps\":{},\"elapsed_seconds\":{},\"mean_loss\":{}}}\n",
			snapshot.step_count(),
			json_number(snapshot.elapsed().as_secs_f64()),
			json_number(snapshot.training_mean_loss()),
		);
		self.buffer.extend_from_slice(line.as_bytes());
		Ok(())
	}

	fn append_committed_metrics(&mut self, context: &TrainingCallbackContext<'_>) -> Result<()> {
		let entries = context.committed_metrics();
		if self.written_committed < entries.len() {
			for entry in &entries[self.written_committed..] {
				let line = format!(
					"{{\"type\":\"metric\",\"epoch\":{},\"step\":{},\"split\":{},\"name\":{},\"value\":{}}}\n",
					entry.epoch,
					entry.step,
					json_string(&entry.split),
					json_string(&entry.name),
					json_number(entry.value),
				);
				self.buffer.extend_from_slice(line.as_bytes());
			}
			self.written_committed = entries.len();
		}
		Ok(())
	}

	fn ensure_open(&mut self) -> Result<()> {
		if self.file.is_none() {
			self.begin()?;
		}
		Ok(())
	}

	fn flush(&mut self) -> Result<()> {
		if self.buffer.is_empty() {
			return Ok(());
		}
		self.ensure_open()?;
		let file = self.file.as_mut().expect("begin opened metrics JSONL");
		file
			.write_all(&self.buffer)
			.map_err(|error| Error::io("write training JSONL", error))?;
		file
			.flush()
			.map_err(|error| Error::io("flush training JSONL", error))?;
		self.buffer.clear();
		Ok(())
	}

	fn finish(&mut self) -> Result<()> {
		self.flush()?;
		self.file = None;
		Ok(())
	}
}

impl TrainingCallback for JsonlLoggerCallback {
	fn on_train_begin(
		&mut self,
		_context: &mut TrainingCallbackContext<'_>,
	) -> Result<TrainingControl> {
		self.begin()?;
		Ok(TrainingControl::Continue)
	}

	fn on_step_end(&mut self, context: &mut TrainingCallbackContext<'_>) -> Result<TrainingControl> {
		self.append_step(context)?;
		self.append_committed_metrics(context)?;
		self.flush()?;
		Ok(TrainingControl::Continue)
	}

	fn on_epoch_end(&mut self, context: &mut TrainingCallbackContext<'_>) -> Result<TrainingControl> {
		self.append_epoch(context)?;
		self.append_committed_metrics(context)?;
		self.flush()?;
		Ok(TrainingControl::Continue)
	}

	fn on_train_end(&mut self, context: &mut TrainingCallbackContext<'_>) -> Result<TrainingControl> {
		self.append_train_end(context)?;
		self.append_committed_metrics(context)?;
		self.finish()?;
		Ok(TrainingControl::Continue)
	}
}

/// Format an f64 as a JSON number; non-finite values become `null` (strict JSON).
fn json_number(value: f64) -> String {
	if value.is_finite() {
		format!("{value}")
	} else {
		"null".to_owned()
	}
}

/// Format a string as a JSON string literal.
fn json_string(value: &str) -> String {
	match serde_json::to_string(value) {
		Ok(escaped) => escaped,
		Err(_) => "null".to_owned(),
	}
}
