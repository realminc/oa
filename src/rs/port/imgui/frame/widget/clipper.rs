//! Virtualized list clipping from Dear ImGui v1.93.1-docking (144727f).
//!
//! imgui.cpp: `ImGuiListClipper` (`Begin`, `IncludeItemsByIndex`, `Step`,
//! `SeekCursorForItem`, `End`, `ImGuiListClipper_SortAndFuseRanges`).
//!
//! Mechanical Rust adaptation: borrows [`Frame`] per `step()` call instead of
//! storing a raw context pointer, so the borrow checker enforces frame scope
//! and prevents use-after-frame errors. Works in both regular vertical layouts
//! and inside `with_table` scopes (including tables with frozen header rows).

use std::ops::Range;

use super::super::Frame;

#[derive(Clone, Copy, Debug)]
struct ClipRange {
	min: usize,
	max: usize,
}

/// Efficiently clip large lists of uniformly-sized vertical items.
/// Donor: `imgui.h::ImGuiListClipper` / `imgui.cpp::ImGuiListClipper::Step`.
#[allow(dead_code)]
pub struct ListClipper {
	items_count: usize,
	items_height: f32,
	step_no: usize,
	start_pos_y: f64,
	already_submitted: usize,
	included: Vec<ClipRange>,
	ranges: Vec<ClipRange>,
	finished: bool,
}

#[allow(dead_code)]
impl ListClipper {
	/// Create a clipper for `items_count` items. Pass `items_height <= 0.0` to
	/// auto-measure item height from item `0` on the first step, or pass a
	/// positive stride (e.g. `row_h`) to skip the measurement step.
	pub fn new(items_count: usize, items_height: f32) -> Self {
		Self {
			items_count,
			items_height: if items_height > 0.0 {
				items_height
			} else {
				0.0
			},
			step_no: 0,
			start_pos_y: 0.0,
			already_submitted: 0,
			included: Vec::new(),
			ranges: Vec::new(),
			finished: false,
		}
	}

	/// Force item `index` to be yielded even if outside the visible clip rect.
	/// Must be called before the first [`Self::step`].
	pub fn include_item(&mut self, index: usize) {
		self.include_range(index, index.saturating_add(1));
	}

	/// Force `[begin, end)` to be yielded even if outside the visible clip rect.
	/// Must be called before the first [`Self::step`].
	pub fn include_range(&mut self, begin: usize, end: usize) {
		if self.step_no == 0 && begin < end {
			self.included.push(ClipRange {
				min: begin,
				max: end,
			});
		}
	}

	/// Return the next visible `[start..end)` range of item indices, advancing
	/// the cursor (or active table row cursor) across skipped items. Returns
	/// `None` once all ranges are processed and seeks to the exact end of the
	/// list so total scroll content height is preserved.
	pub fn step(&mut self, frame: &mut Frame<'_>) -> Option<Range<usize>> {
		if self.finished {
			return None;
		}
		// Flush any open table row before measuring or seeking Y.
		if frame.active_table.is_some() {
			frame.table_flush_row_for_clipper();
		}
		if self.items_count == 0 {
			self.finished = true;
			return None;
		}

		let mut calc_clipping = false;
		if self.step_no == 0 {
			self.start_pos_y = f64::from(frame.clipper_cursor_y());
			if self.items_height <= 0.0 {
				// Step 0 with unknown height: emit item 0 so we can measure its stride.
				self.step_no = 1;
				self.already_submitted = 1.min(self.items_count);
				return Some(0..self.already_submitted);
			}
			calc_clipping = true;
		}

		if self.items_height <= 0.0 {
			let cur_y = f64::from(frame.clipper_cursor_y());
			let measured = (cur_y - self.start_pos_y) / (self.already_submitted.max(1) as f64);
			if measured <= 0.0 || !measured.is_finite() {
				self.finished = true;
				return None;
			}
			self.items_height = measured as f32;
			calc_clipping = true;
		}

		if calc_clipping {
			let mut ranges: Vec<ClipRange> = Vec::with_capacity(self.included.len() + 3);
			for r in self.included.drain(..) {
				let min = r.min.clamp(self.already_submitted, self.items_count);
				let max = r.max.clamp(min, self.items_count);
				if min < max {
					ranges.push(ClipRange { min, max });
				}
			}

			let clip = frame.clipper_visible_clip();
			let stride = f64::from(self.items_height);
			let base_y = self.start_pos_y;
			let pos_to_range = |min_y: f32, max_y: f32| -> Option<ClipRange> {
				if max_y <= min_y {
					return None;
				}
				let m1 = ((f64::from(min_y) - base_y) / stride).floor() as isize;
				let m2 = ((f64::from(max_y) - base_y) / stride + 0.999_999).floor() as isize;
				let max_idx = self.items_count as isize;
				let lo = m1.clamp(self.already_submitted as isize, max_idx) as usize;
				let hi = m2.clamp(lo as isize, max_idx) as usize;
				(lo < hi).then_some(ClipRange { min: lo, max: hi })
			};

			// Visible viewport range.
			if let Some(vis) = pos_to_range(clip.min[1], clip.max[1]) {
				ranges.push(vis);
			}

			// Include focused/nav-scoring ranges so keyboard navigation can land
			// on off-screen items (donor imgui.cpp:3660-3676).
			if let Some((nav_min_y, nav_max_y)) = frame.clipper_nav_y_range()
				&& let Some(r) = pos_to_range(nav_min_y, nav_max_y)
			{
				ranges.push(r);
			}

			self.ranges = sort_and_fuse_ranges(ranges);
			self.step_no = 0;
		}

		while self.step_no < self.ranges.len() {
			let range = self.ranges[self.step_no];
			self.step_no += 1;
			let start = range.min.max(self.already_submitted);
			let end = range.max.min(self.items_count);
			if start >= end {
				continue;
			}
			if start > self.already_submitted {
				let target_y = (self.start_pos_y + (start as f64) * f64::from(self.items_height)) as f32;
				frame.clipper_seek_y(target_y, self.items_height);
			}
			self.already_submitted = end;
			return Some(start..end);
		}

		// Final seek to the end of the full list so scrollbar extent matches all items.
		let end_y =
			(self.start_pos_y + (self.items_count as f64) * f64::from(self.items_height)) as f32;
		frame.clipper_seek_y(end_y, self.items_height);
		self.finished = true;
		None
	}
}

/// Donor `ImGuiListClipper_SortAndFuseRanges`: sort ascending by `min` and
/// merge overlapping or adjacent intervals.
fn sort_and_fuse_ranges(mut ranges: Vec<ClipRange>) -> Vec<ClipRange> {
	if ranges.len() <= 1 {
		return ranges;
	}
	ranges.sort_by_key(|r| (r.min, r.max));
	let mut merged: Vec<ClipRange> = Vec::with_capacity(ranges.len());
	for r in ranges {
		if let Some(last) = merged.last_mut()
			&& r.min <= last.max
		{
			last.max = last.max.max(r.max);
		} else {
			merged.push(r);
		}
	}
	merged
}
