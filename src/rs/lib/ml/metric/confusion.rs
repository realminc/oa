//! Mergeable confusion counts with macro/micro derivation at observation time.

use crate::{DType, Error, Matrix, Result};

/// Per-class actual×predicted integer counts behind one-vs-rest metrics.
///
/// Counts merge by elementwise addition, so arbitrarily partitioned evaluation
/// is exact. Precision, recall, and F1 — macro and micro — derive only at
/// observation time, never per batch. A class absent from both predictions
/// and labels reports zero for its derived values, matching the existing host
/// contract; micro ratios with a zero denominator report NaN.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ConfusionCounts {
	/// Flattened `[actual][predicted]` counts, row-major over `classes`.
	counts: Vec<u64>,
	classes: usize,
}

impl ConfusionCounts {
	/// Construct empty counts for `classes` classes.
	#[must_use]
	pub fn new(classes: usize) -> Self {
		Self {
			counts: vec![0; classes * classes],
			classes,
		}
	}

	/// Add one batch of host-observed predicted and actual class indices.
	///
	/// # Errors
	///
	/// Returns an error when the slices differ in length or an index is out of range.
	pub fn update(&mut self, predicted: &[u32], actual: &[u32]) -> Result<()> {
		if predicted.len() != actual.len() {
			return Err(Error::invalid_argument(format!(
				"confusion counts require paired predictions and labels; found {} and {}",
				predicted.len(),
				actual.len(),
			)));
		}
		for (&prediction, &label) in predicted.iter().zip(actual) {
			let (prediction, label) = (prediction as usize, label as usize);
			if prediction >= self.classes || label >= self.classes {
				return Err(Error::invalid_argument(format!(
					"class index out of range for {} classes",
					self.classes,
				)));
			}
			self.counts[label * self.classes + prediction] += 1;
		}
		Ok(())
	}

	/// Read back logits and labels and accumulate one evaluation batch.
	///
	/// Argmax runs on the host after readback — an explicit host-observation
	/// boundary sized for evaluation batches, equal maximum logits selecting
	/// the first class exactly as the device argmax contract does.
	///
	/// # Errors
	///
	/// Returns an error for non-rank-two F32 logits, mismatched or non-integer
	/// labels, class counts that disagree with construction, or readback failure.
	pub fn update_device(&mut self, logits: &Matrix, labels: &Matrix) -> Result<()> {
		let &[samples, classes] = logits.shape() else {
			return Err(Error::invalid_argument(format!(
				"confusion logits must be rank two; found {:?}",
				logits.shape(),
			)));
		};
		if logits.dtype() != DType::F32 || classes != self.classes {
			return Err(Error::invalid_argument(
				"confusion logits must be F32 with the constructed class count",
			));
		}
		if labels.num_elements() != samples
			|| !matches!(labels.dtype(), DType::U8 | DType::U32 | DType::I32)
		{
			return Err(Error::invalid_argument(
				"confusion labels must carry one integer class per logit row",
			));
		}
		let values = logits.read_f32()?;
		let label_values = labels.read::<u32>()?;
		let mut predicted = Vec::with_capacity(samples);
		let mut actual = Vec::with_capacity(samples);
		for (row_index, &label) in label_values.iter().enumerate() {
			let row = &values[row_index * classes..(row_index + 1) * classes];
			let argmax = row
				.iter()
				.enumerate()
				.rev()
				.max_by(|a, b| a.1.total_cmp(b.1))
				.map(|(index, _)| index)
				.ok_or_else(|| Error::invalid_argument("confusion logit rows must be nonempty"))?;
			predicted.push(argmax as u32);
			actual.push(label);
		}
		self.update(&predicted, &actual)
	}

	/// Merge another instance's counts; class counts must agree.
	///
	/// # Errors
	///
	/// Returns an error when the class counts differ.
	pub fn merge(&mut self, other: &Self) -> Result<()> {
		if self.classes != other.classes {
			return Err(Error::invalid_argument(format!(
				"confusion merge requires equal class counts; found {} and {}",
				self.classes, other.classes,
			)));
		}
		for (total, count) in self.counts.iter_mut().zip(&other.counts) {
			*total += count;
		}
		Ok(())
	}

	/// True positive, false positive, and false negative counts for one class.
	#[must_use]
	pub fn class_counts(&self, class_index: usize) -> (u64, u64, u64) {
		let mut true_positives = 0;
		let mut false_positives = 0;
		let mut false_negatives = 0;
		for index in 0..self.classes {
			if index == class_index {
				true_positives += self.counts[class_index * self.classes + class_index];
			}
			false_positives += self.counts[index * self.classes + class_index];
			false_negatives += self.counts[class_index * self.classes + index];
		}
		false_positives -= self.counts[class_index * self.classes + class_index];
		false_negatives -= self.counts[class_index * self.classes + class_index];
		(true_positives, false_positives, false_negatives)
	}

	fn ratio(numerator: u64, denominator: u64, absent_is_zero: bool) -> f64 {
		if denominator == 0 {
			if absent_is_zero { 0.0 } else { f64::NAN }
		} else {
			numerator as f64 / denominator as f64
		}
	}

	/// Macro precision: the mean of per-class TP/(TP+FP), absent classes zero.
	#[must_use]
	pub fn macro_precision(&self) -> f64 {
		if self.classes == 0 {
			return f64::NAN;
		}
		(0..self.classes)
			.map(|class| {
				let (tp, fp, _) = self.class_counts(class);
				Self::ratio(tp, tp + fp, true)
			})
			.sum::<f64>()
			/ self.classes as f64
	}

	/// Macro recall: the mean of per-class TP/(TP+FN), absent classes zero.
	#[must_use]
	pub fn macro_recall(&self) -> f64 {
		if self.classes == 0 {
			return f64::NAN;
		}
		(0..self.classes)
			.map(|class| {
				let (tp, _, fn_) = self.class_counts(class);
				Self::ratio(tp, tp + fn_, true)
			})
			.sum::<f64>()
			/ self.classes as f64
	}

	/// Macro F1: the mean of per-class harmonic precision/recall means.
	///
	/// A class with zero precision and recall reports zero rather than NaN.
	#[must_use]
	pub fn macro_f1(&self) -> f64 {
		if self.classes == 0 {
			return f64::NAN;
		}
		(0..self.classes)
			.map(|class| {
				let (tp, fp, fn_) = self.class_counts(class);
				let precision = Self::ratio(tp, tp + fp, true);
				let recall = Self::ratio(tp, tp + fn_, true);
				if precision + recall == 0.0 {
					0.0
				} else {
					2.0 * precision * recall / (precision + recall)
				}
			})
			.sum::<f64>()
			/ self.classes as f64
	}

	/// Micro precision/recall/F1 over summed counts, NaN for zero denominators.
	///
	/// For single-label multiclass data all three micro ratios coincide with
	/// accuracy; they are derived independently so multi-label extensions stay
	/// honest.
	#[must_use]
	pub fn micro(&self) -> (f64, f64, f64) {
		let (mut tp, mut fp, mut fn_) = (0, 0, 0);
		for class in 0..self.classes {
			let (c_tp, c_fp, c_fn) = self.class_counts(class);
			tp += c_tp;
			fp += c_fp;
			fn_ += c_fn;
		}
		let precision = Self::ratio(tp, tp + fp, false);
		let recall = Self::ratio(tp, tp + fn_, false);
		let f1 = if precision.is_nan() || recall.is_nan() || precision + recall == 0.0 {
			if precision.is_nan() || recall.is_nan() {
				f64::NAN
			} else {
				0.0
			}
		} else {
			2.0 * precision * recall / (precision + recall)
		};
		(precision, recall, f1)
	}

	/// Total correct over total samples, or NaN when empty.
	#[must_use]
	pub fn accuracy(&self) -> f64 {
		let correct: u64 = (0..self.classes)
			.map(|class| self.counts[class * self.classes + class])
			.sum();
		let total: u64 = self.counts.iter().sum();
		if total == 0 {
			f64::NAN
		} else {
			correct as f64 / total as f64
		}
	}

	/// Return the row-major `[actual][predicted]` table.
	#[must_use]
	pub fn table(&self) -> &[u64] {
		&self.counts
	}

	/// Return the class count the table was constructed with.
	#[must_use]
	pub const fn classes(&self) -> usize {
		self.classes
	}

	/// Drop all accumulated counts.
	pub fn reset(&mut self) {
		self.counts.fill(0);
	}

	pub(crate) fn from_table(classes: usize, counts: Vec<u64>) -> Result<Self> {
		let expected = classes
			.checked_mul(classes)
			.ok_or_else(|| Error::out_of_range("confusion table size overflows usize"))?;
		if counts.len() != expected {
			return Err(Error::invalid_argument(
				"confusion table length does not match classes * classes",
			));
		}
		Ok(Self { counts, classes })
	}
}
