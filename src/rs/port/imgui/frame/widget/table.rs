//! Tables and column layout from Dear ImGui v1.93.1-docking (144727f).
//!
//! imgui_tables.cpp: BeginTable, EndTable, TableSetupColumn,
//! TableSetupScrollFreeze, TableHeadersRow, TableHeader, TableGetSortSpecs,
//! TableSetColumnSortDirection, TableUpdateBorders, TableNextRow,
//! TableNextColumn, TableSetColumnIndex.
//!
//! Uses `channels_split(4)`:
//! - Channel 0: body row backgrounds and borders.
//! - Channel 1: body cell content (clipped below frozen header rows).
//! - Channel 2: frozen row backgrounds and borders (pinned at visible top).
//! - Channel 3: frozen cell content (pinned at visible top).

use super::super::{
	Dir, Font, Frame, Key, MouseButton, MouseCursor, Rect, Texel, button_flags, visible_label,
};

/// Bitflags mirroring `ImGuiTableFlags_` in Dear ImGui v1.93.1-docking.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TableFlags(pub(crate) u32);

#[allow(dead_code)]
impl TableFlags {
	pub const NONE: Self = Self(0);
	pub const RESIZABLE: Self = Self(1 << 0);
	pub const REORDERABLE: Self = Self(1 << 1);
	pub const HIDEABLE: Self = Self(1 << 2);
	pub const SORTABLE: Self = Self(1 << 3);
	pub const CONTEXT_MENU_IN_BODY: Self = Self(1 << 5);
	pub const ROW_BG: Self = Self(1 << 6);
	pub const BORDERS_INNER_H: Self = Self(1 << 7);
	pub const BORDERS_OUTER_H: Self = Self(1 << 8);
	pub const BORDERS_INNER_V: Self = Self(1 << 9);
	pub const BORDERS_OUTER_V: Self = Self(1 << 10);
	pub const BORDERS_H: Self = Self(Self::BORDERS_INNER_H.0 | Self::BORDERS_OUTER_H.0);
	pub const BORDERS_V: Self = Self(Self::BORDERS_INNER_V.0 | Self::BORDERS_OUTER_V.0);
	pub const BORDERS_INNER: Self = Self(Self::BORDERS_INNER_H.0 | Self::BORDERS_INNER_V.0);
	pub const BORDERS_OUTER: Self = Self(Self::BORDERS_OUTER_H.0 | Self::BORDERS_OUTER_V.0);
	pub const BORDERS: Self = Self(Self::BORDERS_INNER.0 | Self::BORDERS_OUTER.0);
	pub const SIZING_FIXED_FIT: Self = Self(1 << 13);
	pub const SIZING_FIXED_SAME: Self = Self(2 << 13);
	pub const SIZING_STRETCH_PROP: Self = Self(3 << 13);
	pub const SIZING_STRETCH_SAME: Self = Self(4 << 13);
	pub const SORT_MULTI: Self = Self(1 << 26);
	pub const SORT_TRISTATE: Self = Self(1 << 27);

	pub(crate) const fn contains(self, other: Self) -> bool {
		(self.0 & other.0) == other.0
	}

	pub const fn or(self, other: Self) -> Self {
		Self(self.0 | other.0)
	}
}

/// Bitflags mirroring `ImGuiTableColumnFlags_` in Dear ImGui v1.93.1-docking.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TableColumnFlags(pub(crate) u32);

#[allow(dead_code)]
impl TableColumnFlags {
	pub const NONE: Self = Self(0);
	pub const DISABLED: Self = Self(1 << 0);
	pub const DEFAULT_HIDE: Self = Self(1 << 1);
	pub const DEFAULT_SORT: Self = Self(1 << 2);
	pub const WIDTH_STRETCH: Self = Self(1 << 3);
	pub const WIDTH_FIXED: Self = Self(1 << 4);
	pub const NO_RESIZE: Self = Self(1 << 5);
	pub const NO_REORDER: Self = Self(1 << 6);
	pub const NO_HIDE: Self = Self(1 << 7);
	pub const NO_CLIP: Self = Self(1 << 8);
	pub const NO_SORT: Self = Self(1 << 9);
	pub const NO_SORT_ASCENDING: Self = Self(1 << 10);
	pub const NO_SORT_DESCENDING: Self = Self(1 << 11);
	pub const NO_HEADER_LABEL: Self = Self(1 << 12);
	pub const PREFER_SORT_ASCENDING: Self = Self(1 << 14);
	pub const PREFER_SORT_DESCENDING: Self = Self(1 << 15);

	pub(crate) const fn contains(self, other: Self) -> bool {
		(self.0 & other.0) == other.0
	}

	pub const fn or(self, other: Self) -> Self {
		Self(self.0 | other.0)
	}
}

/// Sort direction mirroring `ImGuiSortDirection` (`imgui.h`).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(u8)]
pub enum SortDirection {
	#[default]
	None = 0,
	Ascending = 1,
	Descending = 2,
}

/// Single-column sort specification mirroring `ImGuiTableColumnSortSpecs`.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TableColumnSortSpec {
	pub column_user_id: u32,
	pub column_index: usize,
	pub sort_order: usize,
	pub sort_direction: SortDirection,
}

/// Table sorting specifications mirroring `ImGuiTableSortSpecs`.
#[allow(dead_code)]
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TableSortSpecs {
	pub specs: Vec<TableColumnSortSpec>,
	pub specs_dirty: bool,
}

#[derive(Clone, Debug)]
struct ColumnDef {
	label: String,
	user_id: u32,
	flags: TableColumnFlags,
	init_weight_or_width: f32,
	min_x: f32,
	max_x: f32,
}

impl ColumnDef {
	fn avail_sort_directions(&self, table_flags: TableFlags) -> Vec<SortDirection> {
		if !table_flags.contains(TableFlags::SORTABLE) || self.flags.contains(TableColumnFlags::NO_SORT)
		{
			return Vec::new();
		}
		let allow_asc = !self.flags.contains(TableColumnFlags::NO_SORT_ASCENDING);
		let allow_desc = !self.flags.contains(TableColumnFlags::NO_SORT_DESCENDING);
		let mut dirs = Vec::with_capacity(3);
		if self
			.flags
			.contains(TableColumnFlags::PREFER_SORT_DESCENDING)
		{
			if allow_desc {
				dirs.push(SortDirection::Descending);
			}
			if allow_asc {
				dirs.push(SortDirection::Ascending);
			}
		} else {
			if allow_asc {
				dirs.push(SortDirection::Ascending);
			}
			if allow_desc {
				dirs.push(SortDirection::Descending);
			}
		}
		if table_flags.contains(TableFlags::SORT_TRISTATE) {
			dirs.push(SortDirection::None);
		}
		dirs
	}
}

#[derive(Default)]
pub(in super::super) struct TableState {
	pub(in super::super) last_height: f32,
	pub(in super::super) last_header_height: f32,
	/// User-overridden pixel width per column (or stretch weight override).
	pub(in super::super) user_widths: Vec<Option<f32>>,
	/// User-overridden stretch weights per column.
	pub(in super::super) user_weights: Vec<Option<f32>>,
	/// Sort priority per column (`-1` = unsorted, `0..` = sort order).
	pub(in super::super) sort_order: Vec<i16>,
	pub(in super::super) sort_direction: Vec<SortDirection>,
	pub(in super::super) sort_specs_dirty: bool,
	pub(in super::super) sort_initialized: bool,
	pub(in super::super) active_resize_col: Option<usize>,
	pub(in super::super) resize_click_offset: f32,
	/// Visual-to-logical column index mapping (`display_order[visual_pos] = logical_col`).
	pub(in super::super) display_order: Vec<usize>,
	/// Per-logical-column visibility/enabled state.
	pub(in super::super) enabled: Vec<bool>,
	pub(in super::super) enabled_initialized: bool,
	pub(in super::super) active_reorder_col: Option<usize>,
	pub(in super::super) reorder_press_x: f32,
	pub(in super::super) reorder_dragged: bool,
}

impl TableState {
	fn ensure_cols(&mut self, count: usize) {
		if self.user_widths.len() != count {
			self.user_widths.resize(count, None);
			self.user_weights.resize(count, None);
			self.sort_order.resize(count, -1);
			self.sort_direction.resize(count, SortDirection::None);
			self.sort_initialized = false;
			self.display_order = (0..count).collect();
			self.enabled = vec![true; count];
			self.enabled_initialized = false;
			self.active_reorder_col = None;
			self.reorder_dragged = false;
		}
	}

	fn init_enabled_if_needed(&mut self, columns: &[ColumnDef]) {
		if !self.enabled_initialized {
			self.enabled_initialized = true;
			for (i, col) in columns.iter().enumerate() {
				self.enabled[i] = !col.flags.contains(TableColumnFlags::DEFAULT_HIDE)
					&& !col.flags.contains(TableColumnFlags::DISABLED);
			}
		}
		for (i, col) in columns.iter().enumerate() {
			if col.flags.contains(TableColumnFlags::DISABLED) {
				self.enabled[i] = false;
			} else if col.flags.contains(TableColumnFlags::NO_HIDE) {
				self.enabled[i] = true;
			}
		}
	}

	fn enabled_visual_order(&self, count: usize) -> Vec<usize> {
		self
			.display_order
			.iter()
			.copied()
			.filter(|&i| i < count && self.enabled.get(i).copied().unwrap_or(true))
			.collect()
	}

	fn swap_display_columns(&mut self, col_a: usize, col_b: usize) -> bool {
		let pos_a = self.display_order.iter().position(|&c| c == col_a);
		let pos_b = self.display_order.iter().position(|&c| c == col_b);
		if let (Some(a), Some(b)) = (pos_a, pos_b) {
			self.display_order.swap(a, b);
			return true;
		}
		false
	}

	fn init_sort_if_needed(&mut self, flags: TableFlags, columns: &[ColumnDef]) {
		if !flags.contains(TableFlags::SORTABLE) || self.sort_initialized {
			return;
		}
		self.sort_initialized = true;
		let mut order: i16 = 0;
		for (i, col) in columns.iter().enumerate() {
			if col.flags.contains(TableColumnFlags::DEFAULT_SORT)
				&& !col.flags.contains(TableColumnFlags::NO_SORT)
			{
				let avail = col.avail_sort_directions(flags);
				if let Some(&dir) = avail.first()
					&& dir != SortDirection::None
				{
					self.sort_order[i] = order;
					self.sort_direction[i] = dir;
					order += 1;
					if !flags.contains(TableFlags::SORT_MULTI) {
						break;
					}
				}
			}
		}
		// Fallback default sort on first sortable column unless SortTristate is enabled
		// (donor imgui_tables.cpp::TableSortSpecsSanitize:3214).
		if order == 0 && !flags.contains(TableFlags::SORT_TRISTATE) {
			for (i, col) in columns.iter().enumerate() {
				if !col.flags.contains(TableColumnFlags::NO_SORT) {
					let avail = col.avail_sort_directions(flags);
					if let Some(&dir) = avail.first()
						&& dir != SortDirection::None
					{
						self.sort_order[i] = 0;
						self.sort_direction[i] = dir;
						break;
					}
				}
			}
		}
		self.sort_specs_dirty = true;
	}

	fn next_sort_direction(
		&self,
		col_idx: usize,
		col: &ColumnDef,
		flags: TableFlags,
	) -> SortDirection {
		let avail = col.avail_sort_directions(flags);
		if avail.is_empty() {
			return SortDirection::None;
		}
		if self.sort_order.get(col_idx).copied().unwrap_or(-1) == -1 {
			return avail[0];
		}
		let current = self
			.sort_direction
			.get(col_idx)
			.copied()
			.unwrap_or(SortDirection::None);
		for (n, &dir) in avail.iter().enumerate() {
			if dir == current {
				return avail[(n + 1) % avail.len()];
			}
		}
		avail[0]
	}

	fn set_sort_direction(
		&mut self,
		col_idx: usize,
		dir: SortDirection,
		mut append: bool,
		flags: TableFlags,
		columns: &[ColumnDef],
	) {
		if !flags.contains(TableFlags::SORT_MULTI) {
			append = false;
		}
		let max_order = if append {
			self.sort_order.iter().copied().max().unwrap_or(-1)
		} else {
			-1
		};
		self.sort_direction[col_idx] = dir;
		if dir == SortDirection::None {
			self.sort_order[col_idx] = -1;
		} else if self.sort_order[col_idx] == -1 || !append {
			self.sort_order[col_idx] = if append { max_order + 1 } else { 0 };
		}
		if !append {
			for (i, order) in self.sort_order.iter_mut().enumerate() {
				if i != col_idx {
					*order = -1;
					self.sort_direction[i] = SortDirection::None;
				}
			}
		}
		self.sanitize_sort(flags, columns);
		self.sort_specs_dirty = true;
	}

	/// Donor `TableSortSpecsSanitize`: compact sort_order to `0..N` without gaps.
	fn sanitize_sort(&mut self, flags: TableFlags, columns: &[ColumnDef]) {
		let mut active: Vec<(i16, usize)> = self
			.sort_order
			.iter()
			.enumerate()
			.filter_map(|(i, &o)| (o >= 0).then_some((o, i)))
			.collect();
		active.sort_by_key(|&(o, i)| (o, i));
		if active.len() > 1 && !flags.contains(TableFlags::SORT_MULTI) {
			active.truncate(1);
		}
		self.sort_order.fill(-1);
		for (new_order, (_, col_idx)) in active.iter().enumerate() {
			self.sort_order[*col_idx] = new_order as i16;
		}
		if active.is_empty() && !flags.contains(TableFlags::SORT_TRISTATE) {
			for (i, col) in columns.iter().enumerate() {
				if !col.flags.contains(TableColumnFlags::NO_SORT) {
					let avail = col.avail_sort_directions(flags);
					if let Some(&dir) = avail.first()
						&& dir != SortDirection::None
					{
						self.sort_order[i] = 0;
						self.sort_direction[i] = dir;
						break;
					}
				}
			}
		}
	}

	fn build_sort_specs(&self, columns: &[ColumnDef]) -> TableSortSpecs {
		let mut items: Vec<(i16, usize)> = self
			.sort_order
			.iter()
			.enumerate()
			.filter_map(|(i, &o)| (o >= 0).then_some((o, i)))
			.collect();
		items.sort_by_key(|&(o, i)| (o, i));
		let specs = items
			.into_iter()
			.map(|(o, i)| TableColumnSortSpec {
				column_user_id: columns.get(i).map_or(0, |c| c.user_id),
				column_index: i,
				sort_order: o as usize,
				sort_direction: self
					.sort_direction
					.get(i)
					.copied()
					.unwrap_or(SortDirection::None),
			})
			.collect();
		TableSortSpecs {
			specs,
			specs_dirty: self.sort_specs_dirty,
		}
	}
}

pub(in super::super) struct ActiveTable {
	id: u32,
	flags: TableFlags,
	pub(in super::super) outer_rect: Rect,
	columns: Vec<ColumnDef>,
	setup_done: bool,
	freeze_cols: usize,
	freeze_rows: usize,
	total_rows_emitted: usize,
	frozen_height: f32,
	/// Visible top Y where frozen rows are pinned (`>= outer_rect.min[1]`).
	frozen_pin_y: f32,
	current_row_frozen: bool,
	current_col: Option<usize>,
	row_index: usize,
	pub(in super::super) row_y: f32,
	row_min_height: f32,
	pub(in super::super) row_max_y: f32,
	cell_clip_pushed: bool,
	cell_pad: [f32; 2],
	pub(in super::super) parent_clip: Rect,
	parent_region_bounds: Rect,
	hovered_border_col: Option<usize>,
	resized_col: Option<usize>,
	enabled_order: Vec<usize>,
	enabled_mask: Vec<bool>,
	header_rect: Option<Rect>,
	header_font_size: f32,
	white: Texel,
}

const MIN_COLUMN_WIDTH: f32 = 24.0;
const RESIZE_HIT_HALF_WIDTH: f32 = 4.0;

impl ActiveTable {
	fn body_clip(&self) -> Rect {
		if self.freeze_rows > 0 && self.frozen_height > 0.0 {
			let body_top = (self.frozen_pin_y + self.frozen_height).max(self.parent_clip.min[1]);
			Rect::new(
				[self.parent_clip.min[0], body_top],
				[
					self.parent_clip.max[0],
					self.parent_clip.max[1].max(body_top),
				],
			)
		} else {
			self.parent_clip
		}
	}

	fn current_row_display_y(&self) -> f32 {
		if self.current_row_frozen {
			// Pin frozen rows to `frozen_pin_y` while preserving relative offset
			// from `outer_rect.min[1]`.
			self.frozen_pin_y + (self.row_y - self.outer_rect.min[1])
		} else {
			self.row_y
		}
	}

	fn bg_channel(&self) -> usize {
		if self.current_row_frozen { 2 } else { 0 }
	}

	fn fg_channel(&self) -> usize {
		if self.current_row_frozen { 3 } else { 1 }
	}

	fn finalize_columns(&mut self, state: &mut TableState) {
		if self.setup_done {
			return;
		}
		self.setup_done = true;
		let count = self.columns.len();
		state.ensure_cols(count);
		state.init_enabled_if_needed(&self.columns);
		state.init_sort_if_needed(self.flags, &self.columns);

		self.enabled_mask = state.enabled.clone();
		self.enabled_order = state.enabled_visual_order(count);

		let total_w = self.outer_rect.width().max(1.0);
		let mut fixed_sum = 0.0_f32;
		let mut stretch_weight_sum = 0.0_f32;
		for &i in &self.enabled_order {
			let col = &self.columns[i];
			if col.flags.contains(TableColumnFlags::WIDTH_FIXED) {
				let w = state.user_widths[i]
					.unwrap_or(col.init_weight_or_width)
					.max(0.0);
				fixed_sum += w;
			} else {
				let w = state.user_weights[i]
					.unwrap_or(if col.init_weight_or_width > 0.0 {
						col.init_weight_or_width
					} else {
						1.0
					})
					.max(0.001);
				stretch_weight_sum += w;
			}
		}
		for col in &mut self.columns {
			col.min_x = self.outer_rect.min[0];
			col.max_x = self.outer_rect.min[0];
		}
		let rem_w = (total_w - fixed_sum).max(0.0);
		let mut x = self.outer_rect.min[0];
		let vis_count = self.enabled_order.len();
		for (vis_idx, &i) in self.enabled_order.iter().enumerate() {
			let col = &mut self.columns[i];
			let w = if vis_idx + 1 == vis_count
				&& stretch_weight_sum > 0.0
				&& !col.flags.contains(TableColumnFlags::WIDTH_FIXED)
			{
				(self.outer_rect.max[0] - x).max(0.0)
			} else if col.flags.contains(TableColumnFlags::WIDTH_FIXED) {
				state.user_widths[i]
					.unwrap_or(col.init_weight_or_width)
					.max(0.0)
			} else {
				let weight = state.user_weights[i]
					.unwrap_or(if col.init_weight_or_width > 0.0 {
						col.init_weight_or_width
					} else {
						1.0
					})
					.max(0.001);
				(rem_w * (weight / stretch_weight_sum)).trunc()
			};
			col.min_x = x;
			col.max_x = (x + w).min(self.outer_rect.max[0]);
			x = col.max_x;
		}
	}
}

impl Frame<'_> {
	/// Begin a columned table with `columns_count` columns.
	/// Donor: `imgui_tables.cpp::BeginTable` / `EndTable`.
	#[allow(dead_code)]
	pub fn with_table<T>(
		&mut self,
		label: &str,
		columns_count: usize,
		flags: TableFlags,
		outer_size: [f32; 2],
		font: &Font,
		submit: impl FnOnce(&mut Self) -> T,
	) -> T {
		let cols = columns_count.max(1);
		let id = self.id(label);
		let style = self.context.style.clone();
		let avail = self.content_region_avail();
		let w = if outer_size[0] > 0.0 {
			outer_size[0]
		} else {
			avail[0].max(1.0)
		};
		let start = self.layout.cursor;
		let parent_layout = self.layout.clone();
		let outer_rect = Rect::new(start, [start[0] + w, start[1] + outer_size[1].max(0.0)]);
		let frozen_pin_y = self.clip.min[1].max(start[1]);
		let columns = (0..cols)
			.map(|_| ColumnDef {
				label: String::new(),
				user_id: 0,
				flags: TableColumnFlags::WIDTH_STRETCH,
				init_weight_or_width: 1.0,
				min_x: start[0],
				max_x: start[0],
			})
			.collect();

		let prev_table = self.active_table.replace(ActiveTable {
			id,
			flags,
			outer_rect,
			columns,
			setup_done: false,
			freeze_cols: 0,
			freeze_rows: 0,
			total_rows_emitted: 0,
			frozen_height: 0.0,
			frozen_pin_y,
			current_row_frozen: false,
			current_col: None,
			row_index: 0,
			row_y: start[1],
			row_min_height: 0.0,
			row_max_y: start[1],
			cell_clip_pushed: false,
			cell_pad: style.cell_padding,
			parent_clip: self.clip,
			parent_region_bounds: self.region_bounds,
			hovered_border_col: None,
			resized_col: None,
			enabled_order: Vec::new(),
			enabled_mask: Vec::new(),
			header_rect: None,
			header_font_size: parent_layout.font_size.max(13.0),
			white: font.white,
		});

		// Channels 0/1: body bg & cells. Channels 2/3: frozen header bg & cells.
		self.channels_split(4);
		self.channels_set_current(1);
		let result = submit(self);
		self.table_end_row_current();
		self.table_ensure_layout();

		let finished = self.active_table.take().expect("active table present");
		self.clip = finished.parent_clip;
		self.region_bounds = finished.parent_region_bounds;

		let final_rect = Rect::new(start, [start[0] + w, finished.row_max_y.max(start[1])]);
		let state = self.context.table_states.entry(id).or_default();
		state.last_height = final_rect.height();

		// Draw vertical inner borders (highlighting resized/hovered border) and
		// outer borders into channel 0 (body) and channel 2 (frozen strip).
		let body_top = if finished.freeze_rows > 0 && finished.frozen_height > 0.0 {
			(finished.frozen_pin_y + finished.frozen_height).max(final_rect.min[1])
		} else {
			final_rect.min[1]
		};
		let body_clip = finished.body_clip();
		self.channels_set_current(0);
		self.clip = body_clip;
		if finished.flags.contains(TableFlags::BORDERS_INNER_V)
			|| finished.flags.contains(TableFlags::RESIZABLE)
		{
			let vis_count = finished.enabled_order.len();
			for &i in finished
				.enabled_order
				.iter()
				.take(vis_count.saturating_sub(1))
			{
				let col = &finished.columns[i];
				let is_resized = finished.resized_col == Some(i);
				let is_hovered = finished.hovered_border_col == Some(i);
				let draw_v =
					finished.flags.contains(TableFlags::BORDERS_INNER_V) || is_resized || is_hovered;
				if draw_v {
					let border_col = if is_resized {
						style.colors.separator_active
					} else if is_hovered {
						style.colors.separator_hovered
					} else {
						style.colors.table_border_light
					};
					let thickness = if is_resized || is_hovered { 2.0 } else { 1.0 };
					self.filled_rect(
						Rect::new(
							[col.max_x, body_top],
							[col.max_x + thickness, final_rect.max[1]],
						),
						font.white,
						border_col,
					);
				}
			}
		}

		// Frozen header vertical borders on channel 2 so they sit cleanly above body rows.
		if finished.freeze_rows > 0 && finished.frozen_height > 0.0 {
			let frozen_bottom = finished.frozen_pin_y + finished.frozen_height;
			self.channels_set_current(2);
			self.clip = finished.parent_clip;
			let vis_count = finished.enabled_order.len();
			for &i in finished
				.enabled_order
				.iter()
				.take(vis_count.saturating_sub(1))
			{
				let col = &finished.columns[i];
				let is_resized = finished.resized_col == Some(i);
				let is_hovered = finished.hovered_border_col == Some(i);
				if finished.flags.contains(TableFlags::BORDERS_INNER_V) || is_resized || is_hovered {
					let border_col = if is_resized {
						style.colors.separator_active
					} else if is_hovered {
						style.colors.separator_hovered
					} else {
						style.colors.table_border_light
					};
					let thickness = if is_resized || is_hovered { 2.0 } else { 1.0 };
					self.filled_rect(
						Rect::new(
							[col.max_x, finished.frozen_pin_y],
							[col.max_x + thickness, frozen_bottom],
						),
						font.white,
						border_col,
					);
				}
			}
		}

		self.channels_set_current(0);
		self.clip = finished.parent_clip;
		if finished.flags.contains(TableFlags::BORDERS_OUTER) {
			self.rect_stroke(
				final_rect,
				style.colors.table_border_strong,
				0.0,
				super::super::RoundCorners::NONE,
				1.0,
				font.white,
			);
		}
		self.channels_merge();

		// Table header / body right-click context menu (donor TableOpenContextMenu /
		// TableDrawDefaultContextMenu).
		let has_ctx_menu = finished.flags.contains(TableFlags::HIDEABLE)
			|| finished.flags.contains(TableFlags::REORDERABLE)
			|| finished.flags.contains(TableFlags::RESIZABLE);
		if has_ctx_menu {
			let ctx_id = finished.id ^ 0x4354_5854;
			let pos = self.context.position;
			let in_header = finished.header_rect.is_some_and(|r| r.contains(pos));
			let in_body =
				finished.flags.contains(TableFlags::CONTEXT_MENU_IN_BODY) && final_rect.contains(pos);
			if !self.is_occluded_by_popup()
				&& self.clip.contains(pos)
				&& (in_header || in_body)
				&& self.is_mouse_released(MouseButton::Right)
			{
				self.open_popup_by_id(ctx_id, Rect::new(pos, pos));
			}
			let menu_size = finished.header_font_size;
			let table_id = finished.id;
			let flags = finished.flags;
			let columns = &finished.columns;
			self.with_popup_by_id(ctx_id, [168.0, 0.0], font, |frame| {
				if flags.contains(TableFlags::HIDEABLE) {
					for (i, col) in columns.iter().enumerate() {
						if col.flags.contains(TableColumnFlags::DISABLED) {
							continue;
						}
						let mut vis = frame
							.context
							.table_states
							.get(&table_id)
							.and_then(|s| s.enabled.get(i).copied())
							.unwrap_or(true);
						let name = visible_label(&col.label);
						let display = if name.is_empty() {
							format!("Column {i}##tbl_vis_{i}")
						} else {
							format!("{name}##tbl_vis_{i}")
						};
						let can_hide = !col.flags.contains(TableColumnFlags::NO_HIDE);
						if can_hide {
							if frame.checkbox(&display, &mut vis, font, menu_size)
								&& let Some(state) = frame.context.table_states.get_mut(&table_id)
								&& i < state.enabled.len()
							{
								state.enabled[i] = vis;
							}
						} else {
							let mut locked = true;
							frame.checkbox(&display, &mut locked, font, menu_size);
						}
					}
				}
				if flags.contains(TableFlags::REORDERABLE) || flags.contains(TableFlags::RESIZABLE) {
					if flags.contains(TableFlags::HIDEABLE) {
						frame.separator(font);
					}
					if flags.contains(TableFlags::REORDERABLE)
						&& frame.menu_item("Reset Order", "", false, true, font, menu_size)
					{
						if let Some(state) = frame.context.table_states.get_mut(&table_id) {
							state.display_order = (0..columns.len()).collect();
						}
						frame.close_current_popup();
					}
					if flags.contains(TableFlags::RESIZABLE)
						&& frame.menu_item("Reset Widths", "", false, true, font, menu_size)
					{
						if let Some(state) = frame.context.table_states.get_mut(&table_id) {
							state.user_widths.fill(None);
							state.user_weights.fill(None);
						}
						frame.close_current_popup();
					}
				}
			});
		}

		// Advance parent layout past the table while preserving the enclosing
		// scroll region's origin and accumulated content bounds.
		self.layout = parent_layout;
		self.layout.cursor = start;
		self.item_rect([w, final_rect.height()]);
		self.active_table = prev_table;
		result
	}

	/// Configure column `index` (width or stretch weight and header label).
	/// Donor: `imgui_tables.cpp::TableSetupColumn`.
	#[allow(dead_code)]
	pub fn table_setup_column(
		&mut self,
		index: usize,
		label: &str,
		flags: TableColumnFlags,
		init_width_or_weight: f32,
	) {
		self.table_setup_column_ex(index, label, flags, init_width_or_weight, 0);
	}

	/// Configure column `index` with an explicit `user_id` reported in
	/// [`TableColumnSortSpec::column_user_id`].
	#[allow(dead_code)]
	pub fn table_setup_column_ex(
		&mut self,
		index: usize,
		label: &str,
		flags: TableColumnFlags,
		init_width_or_weight: f32,
		user_id: u32,
	) {
		if let Some(table) = self.active_table.as_mut()
			&& let Some(col) = table.columns.get_mut(index)
		{
			col.label = label.to_owned();
			col.user_id = user_id;
			col.flags = flags;
			col.init_weight_or_width = init_width_or_weight;
		}
	}

	/// Lock `cols` leftmost columns and `rows` topmost rows so they remain
	/// visible while scrolling.
	/// Donor: `imgui_tables.cpp::TableSetupScrollFreeze`.
	#[allow(dead_code)]
	pub fn table_setup_scroll_freeze(&mut self, cols: usize, rows: usize) {
		if let Some(table) = self.active_table.as_mut() {
			table.freeze_cols = cols.min(table.columns.len());
			table.freeze_rows = rows;
		}
	}

	/// Return the current table's sorting specifications if `TableFlags::SORTABLE`
	/// is set. Call [`Self::table_clear_sort_specs_dirty`] once you have sorted
	/// your data.
	/// Donor: `imgui_tables.cpp::TableGetSortSpecs`.
	#[allow(dead_code)]
	pub fn table_sort_specs(&mut self) -> Option<TableSortSpecs> {
		self.table_ensure_layout();
		let table = self.active_table.as_ref()?;
		if !table.flags.contains(TableFlags::SORTABLE) {
			return None;
		}
		let state = self.context.table_states.get(&table.id)?;
		Some(state.build_sort_specs(&table.columns))
	}

	/// Clear `specs_dirty` after sorting user rows.
	#[allow(dead_code)]
	pub fn table_clear_sort_specs_dirty(&mut self) {
		if let Some(table) = self.active_table.as_ref()
			&& let Some(state) = self.context.table_states.get_mut(&table.id)
		{
			state.sort_specs_dirty = false;
		}
	}

	/// Query the computed pixel width of column `index` (after layout).
	#[allow(dead_code)]
	pub(crate) fn table_column_width(&mut self, index: usize) -> f32 {
		self.table_ensure_layout();
		self
			.active_table
			.as_ref()
			.and_then(|t| t.columns.get(index))
			.map_or(0.0, |c| (c.max_x - c.min_x).max(0.0))
	}

	/// Enable or hide logical column `index` (respecting `DISABLED` and `NO_HIDE`).
	/// Donor: `imgui_tables.cpp::TableSetColumnEnabled`.
	#[allow(dead_code)]
	pub(crate) fn table_set_column_enabled(&mut self, index: usize, enabled: bool) {
		self.table_ensure_layout();
		let Some((table_id, col_flags, count)) = self.active_table.as_ref().and_then(|t| {
			t.columns
				.get(index)
				.map(|c| (t.id, c.flags, t.columns.len()))
		}) else {
			return;
		};
		if col_flags.contains(TableColumnFlags::DISABLED)
			|| (col_flags.contains(TableColumnFlags::NO_HIDE) && !enabled)
		{
			return;
		}
		let state = self.context.table_states.entry(table_id).or_default();
		state.ensure_cols(count);
		if index < state.enabled.len() && state.enabled[index] != enabled {
			state.enabled[index] = enabled;
			if let Some(table) = self.active_table.as_mut() {
				table.setup_done = false;
				table.finalize_columns(state);
			}
		}
	}

	/// Return whether logical column `index` is currently enabled/visible.
	#[allow(dead_code)]
	pub(crate) fn table_is_column_enabled(&mut self, index: usize) -> bool {
		self.table_ensure_layout();
		self
			.active_table
			.as_ref()
			.and_then(|t| t.enabled_mask.get(index).copied())
			.unwrap_or(false)
	}

	/// Return the current visual-to-logical column display order for the active table.
	#[allow(dead_code)]
	pub(crate) fn table_column_display_order(&mut self) -> Vec<usize> {
		self.table_ensure_layout();
		let Some(table_id) = self.active_table.as_ref().map(|t| t.id) else {
			return Vec::new();
		};
		self
			.context
			.table_states
			.get(&table_id)
			.map(|s| s.display_order.clone())
			.unwrap_or_default()
	}

	fn table_ensure_layout(&mut self) {
		let needs_setup = self
			.active_table
			.as_ref()
			.is_some_and(|table| !table.setup_done);
		if !needs_setup {
			return;
		}
		let id = self.active_table.as_ref().expect("active table").id;
		let state = self.context.table_states.entry(id).or_default();
		if let Some(table) = self.active_table.as_mut() {
			table.finalize_columns(state);
		}
		self.table_update_borders();
	}

	/// Interactive column border hit-testing and width resizing.
	/// Donor: `imgui_tables.cpp::TableUpdateBorders`.
	fn table_update_borders(&mut self) {
		let Some(table_flags) = self.active_table.as_ref().map(|t| t.flags) else {
			return;
		};
		if !table_flags.contains(TableFlags::RESIZABLE) {
			return;
		}
		let (
			table_id,
			outer_rect,
			parent_clip,
			frozen_pin_y,
			freeze_rows,
			col_count,
			enabled_order,
			col_snapshot,
		) = {
			let table = self.active_table.as_ref().expect("active table");
			let snap: Vec<(f32, f32, TableColumnFlags)> = table
				.columns
				.iter()
				.map(|c| (c.min_x, c.max_x, c.flags))
				.collect();
			(
				table.id,
				table.outer_rect,
				table.parent_clip,
				table.frozen_pin_y,
				table.freeze_rows,
				table.columns.len(),
				table.enabled_order.clone(),
				snap,
			)
		};
		let vis_count = enabled_order.len();
		if vis_count < 2 {
			return;
		}
		let (last_height, last_header_h) = self
			.context
			.table_states
			.get(&table_id)
			.map_or((0.0, 24.0), |s| {
				(s.last_height, s.last_header_height.max(18.0))
			});
		let hit_y1 = if freeze_rows > 0 {
			frozen_pin_y
		} else {
			outer_rect.min[1]
		};
		let hit_y2 = (hit_y1 + last_height.max(last_header_h)).min(parent_clip.max[1]);
		if hit_y2 <= hit_y1 {
			return;
		}

		let saved_clip = self.clip;
		self.clip = parent_clip;
		let mut hovered_col: Option<usize> = None;
		let mut resized_col: Option<usize> = None;
		let mut resize_delta: Option<(usize, usize, f32)> = None;
		let mut reset_pair: Option<(usize, usize)> = None;

		for vis_i in 0..vis_count - 1 {
			let left_i = enabled_order[vis_i];
			let right_i = enabled_order[vis_i + 1];
			let (min_x, max_x, col_flags) = col_snapshot[left_i];
			let next_flags = col_snapshot[right_i].2;
			if col_flags.contains(TableColumnFlags::NO_RESIZE)
				|| (col_flags.contains(TableColumnFlags::WIDTH_STRETCH)
					&& next_flags.contains(TableColumnFlags::NO_RESIZE)
					&& next_flags.contains(TableColumnFlags::WIDTH_FIXED))
			{
				continue;
			}
			let border_id = table_id ^ ((left_i as u32 + 1).wrapping_mul(0x9E37_79B9));
			let hit_rect = Rect::new(
				[max_x - RESIZE_HIT_HALF_WIDTH, hit_y1],
				[max_x + RESIZE_HIT_HALF_WIDTH, hit_y2],
			);
			let was_active = self.context.active == Some(border_id);
			let behavior = self.button_behavior(
				border_id,
				hit_rect,
				hit_rect,
				button_flags::PRESSED_ON_CLICK
					| button_flags::PRESSED_ON_DOUBLE_CLICK
					| button_flags::NO_NAV_FOCUS,
			);
			if behavior.pressed && self.is_mouse_double_clicked(MouseButton::Left) {
				reset_pair = Some((left_i, right_i));
				self.context.clear_active(border_id);
				continue;
			}
			if behavior.held {
				if !was_active {
					let offset = self.mouse_pos()[0] - max_x;
					if let Some(state) = self.context.table_states.get_mut(&table_id) {
						state.active_resize_col = Some(left_i);
						state.resize_click_offset = offset;
					}
				}
				let click_offset = self
					.context
					.table_states
					.get(&table_id)
					.map_or(0.0, |s| s.resize_click_offset);
				let target_x = self.mouse_pos()[0] - click_offset;
				let new_w = (target_x - min_x).max(MIN_COLUMN_WIDTH);
				resized_col = Some(left_i);
				hovered_col = Some(left_i);
				resize_delta = Some((left_i, right_i, new_w));
				self.set_mouse_cursor(MouseCursor::ResizeEW);
			} else if behavior.hovered {
				hovered_col = Some(left_i);
				self.set_mouse_cursor(MouseCursor::ResizeEW);
			}
		}
		self.clip = saved_clip;

		if let Some((col_i, next_i)) = reset_pair {
			if let Some(state) = self.context.table_states.get_mut(&table_id) {
				state.ensure_cols(col_count);
				state.user_widths[col_i] = None;
				state.user_weights[col_i] = None;
				state.user_widths[next_i] = None;
				state.user_weights[next_i] = None;
			}
			if let Some(table) = self.active_table.as_mut() {
				table.setup_done = false;
				let state = self.context.table_states.entry(table_id).or_default();
				table.finalize_columns(state);
			}
		} else if let Some((col_i, next_i, requested_w)) = resize_delta {
			let cur_min_x = col_snapshot[col_i].0;
			let next_max_x = col_snapshot[next_i].1;
			let pair_total = (next_max_x - cur_min_x).max(MIN_COLUMN_WIDTH * 2.0);
			let clamped_w = requested_w.clamp(MIN_COLUMN_WIDTH, pair_total - MIN_COLUMN_WIDTH);
			let next_w = (pair_total - clamped_w).max(MIN_COLUMN_WIDTH);
			let col_fixed = col_snapshot[col_i]
				.2
				.contains(TableColumnFlags::WIDTH_FIXED);
			let next_fixed = col_snapshot[next_i]
				.2
				.contains(TableColumnFlags::WIDTH_FIXED);

			let state = self.context.table_states.entry(table_id).or_default();
			state.ensure_cols(col_count);
			match (col_fixed, next_fixed) {
				(true, true) => {
					state.user_widths[col_i] = Some(clamped_w.round());
					state.user_widths[next_i] = Some(next_w.round());
				}
				(true, false) => {
					state.user_widths[col_i] = Some(clamped_w.round());
				}
				(false, true) => {
					state.user_widths[next_i] = Some(next_w.round());
				}
				(false, false) => {
					let w_i = state.user_weights[col_i].unwrap_or_else(|| {
						self
							.active_table
							.as_ref()
							.map_or(1.0, |t| t.columns[col_i].init_weight_or_width.max(0.001))
					});
					let w_next = state.user_weights[next_i].unwrap_or_else(|| {
						self
							.active_table
							.as_ref()
							.map_or(1.0, |t| t.columns[next_i].init_weight_or_width.max(0.001))
					});
					let sum_w = (w_i + w_next).max(0.002);
					let ratio = (clamped_w / pair_total).clamp(0.05, 0.95);
					state.user_weights[col_i] = Some(sum_w * ratio);
					state.user_weights[next_i] = Some(sum_w * (1.0 - ratio));
				}
			}
			if let Some(table) = self.active_table.as_mut() {
				table.setup_done = false;
				let state = self.context.table_states.entry(table_id).or_default();
				table.finalize_columns(state);
			}
		}

		if let Some(table) = self.active_table.as_mut() {
			table.hovered_border_col = hovered_col;
			table.resized_col = resized_col;
		}
	}

	/// Emit the table header row from labels configured with `table_setup_column`.
	/// Supports interactive hover/click sorting, sort indicator arrows, and
	/// drag-header column reordering when `TableFlags::REORDERABLE` is set.
	/// Donor: `imgui_tables.cpp::TableHeadersRow` / `TableHeader`.
	#[allow(dead_code)]
	pub fn table_headers_row(&mut self, font: &Font, size: f32) {
		let style = self.context.style.clone();
		let h = size + style.cell_padding[1] * 2.0 + 2.0;
		self.table_headers_row_with_height(font, size, h);
	}

	/// Emit the table header row with an explicit height.
	#[allow(dead_code)]
	pub fn table_headers_row_with_height(&mut self, font: &Font, size: f32, h: f32) {
		let style = self.context.style.clone();
		self.table_next_row(h, font);
		let (table_id, table_flags, enabled_order, row_rect) = match self.active_table.as_mut() {
			Some(t) => {
				let y = t.current_row_display_y();
				let rect = Rect::new([t.outer_rect.min[0], y], [t.outer_rect.max[0], y + h]);
				t.header_rect = Some(rect);
				t.header_font_size = size;
				(t.id, t.flags, t.enabled_order.clone(), rect)
			}
			None => return,
		};
		if let Some(state) = self.context.table_states.get_mut(&table_id) {
			state.last_header_height = h;
		}

		self.paint_table_row_bg(row_rect, style.colors.table_header_bg, font.white);
		let bg_ch = self.active_table.as_ref().map_or(0, |t| t.bg_channel());
		let fg_ch = self.active_table.as_ref().map_or(1, |t| t.fg_channel());
		let saved_clip = self.clip;
		if let Some(t) = self.active_table.as_ref() {
			self.clip = t.parent_clip;
		}
		self.channels_set_current(bg_ch);
		self.filled_rect(
			Rect::new(
				[row_rect.min[0], row_rect.max[1] - 1.0],
				[row_rect.max[0], row_rect.max[1]],
			),
			font.white,
			style.colors.table_border_strong,
		);
		self.channels_set_current(fg_ch);
		self.clip = saved_clip;

		let shift_held =
			self.context.key_down(Key::LeftShift) || self.context.key_down(Key::RightShift);

		for &idx in &enabled_order {
			if !self.table_set_column_index(idx) {
				continue;
			}
			let (label, col_flags, cell_bg_rect, border_busy) = match self.active_table.as_ref() {
				Some(t) => {
					let c = &t.columns[idx];
					let y = t.current_row_display_y();
					let busy = t.resized_col.is_some() || t.hovered_border_col.is_some();
					(
						c.label.clone(),
						c.flags,
						Rect::new([c.min_x, y], [c.max_x, y + h]),
						busy,
					)
				}
				None => continue,
			};
			let visible = if col_flags.contains(TableColumnFlags::NO_HEADER_LABEL) {
				""
			} else {
				visible_label(&label)
			};

			let sortable = table_flags.contains(TableFlags::SORTABLE)
				&& !col_flags.contains(TableColumnFlags::NO_SORT);
			let reorderable = table_flags.contains(TableFlags::REORDERABLE)
				&& !col_flags.contains(TableColumnFlags::NO_REORDER);

			// Header button behavior (donor TableHeader:3398-3422).
			let hdr_id = self.id(&format!("##tbl_hdr_{idx}_{label}"));
			let content = self.nav_item(hdr_id, cell_bg_rect, false);
			let behavior = if border_busy {
				super::super::Behavior::default()
			} else {
				self.button_behavior(hdr_id, cell_bg_rect, content, button_flags::ALLOW_OVERLAP)
			};

			// Drag-header reordering (donor TableUpdateLayout / TableHeader drag).
			let mut suppress_sort = false;
			if reorderable && !border_busy {
				let mouse_x = self.mouse_pos()[0];
				if behavior.held {
					let (started_drag, is_dragging) = {
						let state = self.context.table_states.entry(table_id).or_default();
						let fresh = state.active_reorder_col != Some(idx);
						if fresh {
							state.active_reorder_col = Some(idx);
							state.reorder_press_x = mouse_x;
							state.reorder_dragged = false;
						}
						if (mouse_x - state.reorder_press_x).abs() > 4.0 {
							state.reorder_dragged = true;
						}
						(fresh, state.reorder_dragged)
					};
					let _ = started_drag;
					if is_dragging {
						self.set_mouse_cursor(MouseCursor::ResizeAll);
						let swap_target = self.active_table.as_ref().and_then(|t| {
							let cur_pos = t.enabled_order.iter().position(|&c| c == idx)?;
							if cur_pos > 0 {
								let left_idx = t.enabled_order[cur_pos - 1];
								let left = &t.columns[left_idx];
								let left_mid = (left.min_x + left.max_x) * 0.5;
								if !left.flags.contains(TableColumnFlags::NO_REORDER) && mouse_x < left_mid {
									return Some(left_idx);
								}
							}
							if cur_pos + 1 < t.enabled_order.len() {
								let right_idx = t.enabled_order[cur_pos + 1];
								let right = &t.columns[right_idx];
								let right_mid = (right.min_x + right.max_x) * 0.5;
								if !right.flags.contains(TableColumnFlags::NO_REORDER) && mouse_x > right_mid {
									return Some(right_idx);
								}
							}
							None
						});
						if let Some(other_idx) = swap_target {
							let swapped = self
								.context
								.table_states
								.get_mut(&table_id)
								.is_some_and(|s| s.swap_display_columns(idx, other_idx));
							if swapped && let Some(table) = self.active_table.as_mut() {
								table.setup_done = false;
								let state = self.context.table_states.entry(table_id).or_default();
								table.finalize_columns(state);
							}
						}
					}
				} else if let Some(state) = self.context.table_states.get_mut(&table_id)
					&& state.active_reorder_col == Some(idx)
				{
					suppress_sort = state.reorder_dragged;
					state.active_reorder_col = None;
					state.reorder_dragged = false;
				}
			}

			if behavior.held || behavior.hovered {
				let bg = if behavior.held {
					style.colors.header_active
				} else {
					style.colors.header_hovered
				};
				self.channels_set_current(bg_ch);
				self.filled_rect(cell_bg_rect, font.white, bg);
				self.channels_set_current(fg_ch);
			}

			if sortable && behavior.pressed && !suppress_sort {
				let col_def = self.active_table.as_ref().map(|t| t.columns[idx].clone());
				let cols_snapshot = self.active_table.as_ref().map(|t| t.columns.clone());
				if let (Some(col_def), Some(cols)) = (col_def, cols_snapshot)
					&& let Some(state) = self.context.table_states.get_mut(&table_id)
				{
					let next_dir = state.next_sort_direction(idx, &col_def, table_flags);
					state.set_sort_direction(idx, next_dir, shift_held, table_flags, &cols);
				}
			}

			// Query active sort indicator for this column.
			let (sort_order, sort_dir) =
				self
					.context
					.table_states
					.get(&table_id)
					.map_or((-1, SortDirection::None), |s| {
						(
							s.sort_order.get(idx).copied().unwrap_or(-1),
							s.sort_direction
								.get(idx)
								.copied()
								.unwrap_or(SortDirection::None),
						)
					});

			let arrow_scale = 0.65_f32;
			let w_arrow = if sortable && sort_order >= 0 && sort_dir != SortDirection::None {
				(size * arrow_scale + style.frame_padding[0]).trunc()
			} else {
				0.0
			};
			let sort_suf = if sort_order > 0 && w_arrow > 0.0 {
				format!("{}", sort_order + 1)
			} else {
				String::new()
			};
			let w_sort_text = if !sort_suf.is_empty() {
				style.item_inner_spacing[0] + font.line_width(&sort_suf, size)
			} else {
				0.0
			};

			let cell_w = self.content_region_avail()[0].max(0.0);
			let rect = self.item_rect([cell_w, h]);
			let label_max_x = (rect.max[0] - w_arrow - w_sort_text).max(rect.min[0]);
			let label_rect = Rect::new(rect.min, [label_max_x, rect.max[1]]);
			self.label_ellipsis(
				visible,
				font,
				size,
				label_rect,
				[0.0, 0.5],
				style.colors.text,
			);

			// Draw sort order suffix & up/down arrow (donor TableHeader:3451-3465).
			if w_arrow > 0.0 {
				let mut x = (rect.max[0] - w_arrow - w_sort_text).max(rect.min[0]);
				if !sort_suf.is_empty() {
					let suf_rect = Rect::new([x, rect.min[1]], [x + w_sort_text, rect.max[1]]);
					self.label(
						&sort_suf,
						font,
						size,
						suf_rect,
						[0.0, 0.5],
						super::super::mul_alpha(style.colors.text, 0.70),
					);
					x += w_sort_text;
				}
				let asz = size * arrow_scale;
				let dir = if sort_dir == SortDirection::Ascending {
					Dir::Up
				} else {
					Dir::Down
				};
				self.arrow(
					[
						x + (w_arrow - asz) * 0.5,
						rect.min[1] + (rect.height() - asz) * 0.5,
					],
					asz,
					style.colors.text,
					dir,
					font.white,
				);
			}
		}

		// Reset row_index parity so first data row starts at 0.
		if let Some(table) = self.active_table.as_mut() {
			table.row_index = 0;
		}
	}

	/// Begin a new table row, closing the previous row and painting alternating
	/// row backgrounds / horizontal borders.
	#[allow(dead_code)]
	pub fn table_next_row(&mut self, min_row_height: f32, _font: &Font) {
		self.table_end_row_current();
		self.table_ensure_layout();
		let Some(table) = self.active_table.as_mut() else {
			return;
		};
		table.row_y = table.row_max_y;
		table.row_min_height = min_row_height;
		table.row_max_y = table.row_y + min_row_height;
		table.current_row_frozen = table.total_rows_emitted < table.freeze_rows;
		table.total_rows_emitted += 1;
		table.current_col = None;
		let fg = table.fg_channel();
		self.channels_set_current(fg);
	}

	pub(in super::super) fn table_end_row_current(&mut self) {
		let Some(table) = self.active_table.as_mut() else {
			return;
		};
		let white = table.white;
		if table.cell_clip_pushed {
			table.cell_clip_pushed = false;
			let cur_y = if table.current_row_frozen {
				let offset = self.layout.cursor[1] - table.frozen_pin_y;
				table.outer_rect.min[1] + offset
			} else {
				self.layout.cursor[1]
			};
			if cur_y > table.row_max_y {
				table.row_max_y = cur_y;
			}
			self.clip = table.parent_clip;
		}
		if table.current_row_frozen {
			table.frozen_height = (table.row_max_y - table.outer_rect.min[1]).max(table.frozen_height);
		}
		if table.current_col.is_none() {
			table.current_row_frozen = false;
			return;
		}
		let disp_y = table.current_row_display_y();
		let row_h = (table.row_max_y - table.row_y).max(0.0);
		let row_rect = Rect::new(
			[table.outer_rect.min[0], disp_y],
			[table.outer_rect.max[0], disp_y + row_h],
		);
		let row_index = table.row_index;
		let flags = table.flags;
		let is_frozen = table.current_row_frozen;
		let bg_ch = table.bg_channel();
		let fg_ch = table.fg_channel();
		table.row_index += 1;
		table.current_col = None;
		table.current_row_frozen = false;

		let style = self.context.style.clone();
		if !is_frozen && flags.contains(TableFlags::ROW_BG) {
			let bg = if row_index % 2 == 1 {
				style.colors.table_row_bg_alt
			} else {
				style.colors.table_row_bg
			};
			if bg >> 24 != 0 {
				self.paint_table_row_bg(row_rect, bg, white);
			}
		}
		if flags.contains(TableFlags::BORDERS_INNER_H) {
			let saved_clip = self.clip;
			if let Some(t) = self.active_table.as_ref() {
				self.clip = if is_frozen {
					t.parent_clip
				} else {
					t.body_clip()
				};
			}
			self.channels_set_current(bg_ch);
			self.filled_rect(
				Rect::new(
					[row_rect.min[0], row_rect.max[1] - 1.0],
					[row_rect.max[0], row_rect.max[1]],
				),
				white,
				style.colors.table_border_light,
			);
			self.channels_set_current(fg_ch);
			self.clip = saved_clip;
		}
	}

	/// Flush an active table row (used by `ListClipper`).
	pub(in super::super) fn table_flush_row_for_clipper(&mut self) {
		self.table_end_row_current();
	}

	/// Advance active table row cursor when `ListClipper` skips over rows.
	pub(in super::super) fn table_clipper_seek(&mut self, target_y: f32, item_h: f32) {
		if let Some(table) = self.active_table.as_mut()
			&& target_y > table.row_max_y
		{
			if item_h > 0.0 {
				let skipped = ((target_y - table.row_max_y) / item_h).round().max(0.0) as usize;
				table.row_index += skipped;
				table.total_rows_emitted += skipped;
			}
			table.row_y = target_y;
			table.row_max_y = target_y;
		}
	}

	/// Advance to the next column (returning `false` after the last column).
	#[allow(dead_code)]
	pub fn table_next_column(&mut self) -> bool {
		let next = match self.active_table.as_ref() {
			Some(t) => match t.current_col {
				None => 0,
				Some(c) => c + 1,
			},
			None => return false,
		};
		self.table_set_column_index(next)
	}

	/// Activate column `col_index`, updating layout origin, available width, and
	/// per-cell clip rectangle.
	#[allow(dead_code)]
	pub fn table_set_column_index(&mut self, col_index: usize) -> bool {
		self.table_ensure_layout();
		let Some(table) = self.active_table.as_mut() else {
			return false;
		};
		if col_index >= table.columns.len() {
			return false;
		}
		if table.cell_clip_pushed {
			let cur_y = if table.current_row_frozen {
				let offset = self.layout.cursor[1] - table.frozen_pin_y;
				table.outer_rect.min[1] + offset
			} else {
				self.layout.cursor[1]
			};
			if cur_y > table.row_max_y {
				table.row_max_y = cur_y;
			}
		}
		table.current_col = Some(col_index);
		if !table.enabled_mask.get(col_index).copied().unwrap_or(true) {
			table.cell_clip_pushed = false;
			return false;
		}
		table.cell_clip_pushed = true;

		let disp_y = table.current_row_display_y();
		let host_clip = if table.current_row_frozen {
			table.parent_clip
		} else {
			table.body_clip()
		};
		let fg_ch = table.fg_channel();
		let col = &table.columns[col_index];
		let pad = table.cell_pad;
		let cell_rect = Rect::new(
			[col.min_x, disp_y],
			[col.max_x, host_clip.max[1].max(disp_y + 1000.0)],
		);
		let inner_min = [col.min_x + pad[0], disp_y + pad[1]];
		let inner_max = [(col.max_x - pad[0]).max(inner_min[0]), cell_rect.max[1]];
		self.clip = host_clip
			.intersection(cell_rect)
			.unwrap_or(super::super::EMPTY_CLIP);
		// The cell already moves with the table; available space subtracts the child scroll.
		self.region_bounds = Rect::new(
			inner_min,
			[
				inner_max[0] + self.region_scroll[0],
				inner_max[1] + self.region_scroll[1],
			],
		);
		let cell_w = (inner_max[0] - inner_min[0]).max(1.0);
		let font_size = self.layout.font_size;
		let spacing = self.layout.spacing;
		let frame_pad_y = self.layout.frame_padding_y;
		let mut cell_layout = super::super::Layout::new(inner_min, cell_w);
		cell_layout.font_size = font_size;
		cell_layout.spacing = spacing;
		cell_layout.frame_padding_y = frame_pad_y;
		self.layout = cell_layout;
		self.channels_set_current(fg_ch);
		true
	}

	pub(in super::super) fn table_body_clip(&self) -> Option<Rect> {
		self.active_table.as_ref().map(|t| {
			if t.current_row_frozen {
				t.parent_clip
			} else {
				t.body_clip()
			}
		})
	}

	pub(in super::super) fn paint_table_row_bg(&mut self, rect: Rect, color: u32, white: Texel) {
		let saved_clip = self.clip;
		let (bg_ch, fg_ch) = if let Some(table) = self.active_table.as_ref() {
			self.clip = if table.current_row_frozen {
				table.parent_clip
			} else {
				table.body_clip()
			};
			(table.bg_channel(), table.fg_channel())
		} else {
			(0, 1)
		};
		self.channels_set_current(bg_ch);
		self.filled_rect(rect, white, color);
		self.channels_set_current(fg_ch);
		self.clip = saved_clip;
	}
}
