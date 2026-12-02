//! Exact completed-step and committed-metrics CSV training log.
//!
//! Port provenance: `oa/ml/callbacks.h` and `oa/ml/callbacks.cpp`.

use std::{
	fs::File,
	io::Write,
	path::{Path, PathBuf},
};

use crate::{Error, Result};

use super::super::{TrainingCallback, TrainingCallbackContext, TrainingControl};

const HEADER: &str = concat!(
	"epoch,step,batch_size,sequence_length,sequence_unit,source_unit,",
	"loss,gpu_ms,wall_ms_per_step,wall_samples_per_second,",
	"gpu_samples_per_second,wall_units_per_second,gpu_units_per_second,",
	"wall_source_units_per_second,gpu_source_units_per_second\n",
);
const METRICS_HEADER: &str = "epoch,step,split,name,value\n";
const FLUSH_THRESHOLD: usize = 64 * 1024;

/// Buffered one-row-per-completed-step CSV logger with optional companion
/// committed-metrics CSV fed directly from the shared training history bus.
///
/// File creation, writes, and close-time flushing happen only at explicit
/// callback boundaries. Abandoning the callback discards any unflushed host
/// buffer; `Drop` does not hide an I/O failure.
pub struct CsvLoggerCallback {
	path: PathBuf,
	file: Option<File>,
	buffer: Vec<u8>,
	metrics_path: Option<PathBuf>,
	metrics_file: Option<File>,
	metrics_buffer: Vec<u8>,
	written_committed: usize,
}

impl CsvLoggerCallback {
	/// Construct a logger that truncates `path` when training begins.
	pub fn new(path: impl Into<PathBuf>) -> Self {
		Self {
			path: path.into(),
			file: None,
			buffer: Vec::with_capacity(FLUSH_THRESHOLD),
			metrics_path: None,
			metrics_file: None,
			metrics_buffer: Vec::new(),
			written_committed: 0,
		}
	}

	/// Also stream every committed metric from the shared history bus into a
	/// companion CSV file (`epoch,step,split,name,value`) without re-deriving
	/// any metric values.
	#[must_use]
	pub fn with_metrics_path(mut self, path: impl Into<PathBuf>) -> Self {
		self.metrics_path = Some(path.into());
		self
	}

	/// Return the configured step-log output path.
	pub fn path(&self) -> &Path {
		&self.path
	}

	/// Return the optional committed-metrics companion CSV path.
	#[must_use]
	pub fn metrics_path(&self) -> Option<&Path> {
		self.metrics_path.as_deref()
	}

	fn begin(&mut self) -> Result<()> {
		self.file = None;
		self.buffer.clear();
		self.metrics_file = None;
		self.metrics_buffer.clear();
		self.written_committed = 0;
		let file = File::create(&self.path).map_err(|error| Error::io("create training CSV", error))?;
		self.file = Some(file);
		self.buffer.extend_from_slice(HEADER.as_bytes());
		if let Some(metrics_path) = &self.metrics_path {
			let metrics_file = File::create(metrics_path)
				.map_err(|error| Error::io("create committed-metrics CSV", error))?;
			self.metrics_file = Some(metrics_file);
			self
				.metrics_buffer
				.extend_from_slice(METRICS_HEADER.as_bytes());
		}
		Ok(())
	}

	fn append_step(&mut self, context: &TrainingCallbackContext<'_>) -> Result<()> {
		if self.file.is_none() {
			return Err(Error::callback(
				"training CSV received a step before train begin",
			));
		}
		let snapshot = context.snapshot();
		let config = context.config();
		let loss = snapshot.last_loss().unwrap_or(f32::NAN);
		let gpu_ms = snapshot
			.last_gpu_time()
			.map_or(f64::NAN, |duration| duration.as_secs_f64() * 1000.0);
		let sequence_unit = csv_field(&config.sequence_unit);
		let source_unit = csv_field(&config.source_unit);
		let row = format!(
			"{},{},{},{},{},{},{loss},{gpu_ms},{},{},{},{},{},{},{}\n",
			snapshot.epoch(),
			snapshot.step_count(),
			config.batch_size,
			config.sequence_length,
			sequence_unit,
			source_unit,
			snapshot.wall_ms_per_step(),
			snapshot.wall_samples_per_second(),
			snapshot.gpu_samples_per_second(),
			snapshot.wall_units_per_second(),
			snapshot.gpu_units_per_second(),
			snapshot.wall_source_units_per_second(),
			snapshot.gpu_source_units_per_second(),
		);
		self.buffer.extend_from_slice(row.as_bytes());
		if self.buffer.len() >= FLUSH_THRESHOLD {
			self.flush()?;
		}
		Ok(())
	}

	fn append_committed_metrics(&mut self, context: &TrainingCallbackContext<'_>) -> Result<()> {
		if self.metrics_file.is_none() {
			return Ok(());
		}
		let entries = context.committed_metrics();
		if self.written_committed < entries.len() {
			for entry in &entries[self.written_committed..] {
				let split = csv_field(&entry.split);
				let name = csv_field(&entry.name);
				let row = format!(
					"{},{},{split},{name},{}\n",
					entry.epoch, entry.step, entry.value
				);
				self.metrics_buffer.extend_from_slice(row.as_bytes());
			}
			self.written_committed = entries.len();
		}
		self.flush_metrics()
	}

	fn flush(&mut self) -> Result<()> {
		if self.buffer.is_empty() {
			return Ok(());
		}
		let file = self
			.file
			.as_mut()
			.ok_or_else(|| Error::callback("training CSV is not open"))?;
		file
			.write_all(&self.buffer)
			.map_err(|error| Error::io("write training CSV", error))?;
		file
			.flush()
			.map_err(|error| Error::io("flush training CSV", error))?;
		self.buffer.clear();
		Ok(())
	}

	fn flush_metrics(&mut self) -> Result<()> {
		if self.metrics_buffer.is_empty() {
			return Ok(());
		}
		let file = self
			.metrics_file
			.as_mut()
			.ok_or_else(|| Error::callback("committed-metrics CSV is not open"))?;
		file
			.write_all(&self.metrics_buffer)
			.map_err(|error| Error::io("write committed-metrics CSV", error))?;
		file
			.flush()
			.map_err(|error| Error::io("flush committed-metrics CSV", error))?;
		self.metrics_buffer.clear();
		Ok(())
	}

	fn finish(&mut self) -> Result<()> {
		self.flush()?;
		self.flush_metrics()?;
		self.file = None;
		self.metrics_file = None;
		Ok(())
	}
}

impl TrainingCallback for CsvLoggerCallback {
	fn on_train_begin(
		&mut self,
		_context: &mut TrainingCallbackContext<'_>,
	) -> Result<TrainingControl> {
		self.begin()?;
		Ok(TrainingControl::Continue)
	}

	fn on_step_end(&mut self, context: &mut TrainingCallbackContext<'_>) -> Result<TrainingControl> {
		self.append_step(context)?;
		Ok(TrainingControl::Continue)
	}

	fn on_epoch_end(&mut self, context: &mut TrainingCallbackContext<'_>) -> Result<TrainingControl> {
		self.flush()?;
		self.append_committed_metrics(context)?;
		Ok(TrainingControl::Continue)
	}

	fn on_train_end(&mut self, context: &mut TrainingCallbackContext<'_>) -> Result<TrainingControl> {
		self.append_committed_metrics(context)?;
		self.finish()?;
		Ok(TrainingControl::Continue)
	}
}

fn csv_field(value: &str) -> String {
	if !value
		.bytes()
		.any(|byte| matches!(byte, b',' | b'"' | b'\n' | b'\r'))
	{
		return value.to_owned();
	}
	format!("\"{}\"", value.replace('"', "\"\""))
}
