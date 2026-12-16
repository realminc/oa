//! `TrainingViewerSource` — non-owning `TrainingSession` dashboard adapter
//! rendered via native Rust Dear ImGui (`crate::imgui`).
//!
//! Donor: `oa/ui/trainingViewer.h`, `oa/ui/trainingViewer.cpp`.
//!
//! Training owns the model, optimizer, graph, and worker thread. The viewer
//! only reads immutable snapshots and enqueues typed commands at the shared
//! safe point, so it can attach to supervised, PPO, DQN, or SAC training
//! without another trainer abstraction.
//!
//! The donor registers its key actions into the `Viewer`-owned `InputSystem`
//! during `init`. The Rust `ViewerLiveSource` seam delivers raw UI events
//! instead, so this source owns one [`InputSystem`] and dispatches the same
//! four actions — Space pause/resume, C checkpoint, E evaluate, S stop.

use std::sync::Mutex;

use crate::imgui::{
	Context, Display, Font, Frame, Key as ImguiKey, ListClipper, Rect, RoundCorners, ScrollbarStyle,
	SelectableFlags, SplitAxis, Style, TabBarFlags, TextureId, TreeNodeFlags, col_from_f32,
	mul_alpha,
};
use crate::input::{
	InputContext, InputEvent, InputEventKind, InputSystem, Key, KeyAction, KeyBinding,
};
use crate::ml::training::{TrainingSession, TrainingSessionSnapshot, TrainingState};
use crate::ui::{ImguiFont, Ui};
pub use crate::viewer::types::TrainingViewerConfig;
use crate::{Color, Error, Event, Result, Runtime, Texture};

use super::widget_input::mouse_button;
use super::{ViewerLiveCapabilities, ViewerLiveSource};

const PREVIEW_TEX_ID: TextureId = TextureId(900_001);

impl Default for TrainingViewerConfig {
	fn default() -> Self {
		Self {
			title: String::from("OA training"),
			history_capacity: 512,
			max_metric_plots: 6,
			show_gpu_timing: true,
			show_wall_timing: true,
			show_preview: true,
		}
	}
}

/// Immutable generated artifact handed from a training/evaluation producer to
/// the viewer. The texture allocation is shared; the timeline event prevents
/// presentation until the producing GPU batch has completed. Replacing a
/// pending frame drops it without ever blocking the training owner.
///
/// Donor: `oa::TrainingPreviewFrame`.
#[derive(Clone)]
pub struct TrainingPreviewFrame {
	/// Produced preview texture, required for publication.
	pub texture: Option<Texture>,
	/// Producer completion event; the frame is promoted only when complete.
	pub completion: Event,
	/// Optional frame label.
	pub label: String,
	/// Training step that produced the frame.
	pub step: i64,
}

/// Non-owning `TrainingSession` dashboard source for `Viewer` live mode.
///
/// Donor: `oa::TrainingViewerSource`.
pub struct TrainingViewerSource {
	session: TrainingSession,
	config: TrainingViewerConfig,
	input: InputSystem,
	snapshot: Option<TrainingSessionSnapshot>,
	series: Vec<Series>,
	last_result_sequence: u64,
	viewer_frame_ms: f32,
	/// 0=responsive, 1/2=explicit metric-card column count.
	metric_columns: usize,
	selected_metric: i32,
	compact_tab: usize,
	preview_split_ratio: f32,
	preview: Mutex<PreviewState>,
	imgui: Context,
	font: Option<ImguiFont>,
}

struct Series {
	name: String,
	values: Vec<f32>,
	color: Color,
	expanded: bool,
}

#[derive(Default)]
struct PreviewState {
	pending: Option<TrainingPreviewFrame>,
	current: Option<TrainingPreviewFrame>,
}

impl TrainingViewerSource {
	/// Attach to `session`. The handle is shared, not owned: enqueueing and
	/// snapshot reads never block the training thread.
	pub fn new(session: &TrainingSession, mut config: TrainingViewerConfig) -> Self {
		config.history_capacity = config.history_capacity.max(2);
		config.max_metric_plots = config.max_metric_plots.clamp(1, 12);
		let mut input = InputSystem::new();
		let binding = |key| KeyBinding {
			key,
			modifiers: crate::input::INPUT_MOD_NONE,
		};
		let pause_session = session.clone();
		input.register_action(KeyAction {
			name: "training-pause-resume".into(),
			binding: binding(Key::Space),
			context: InputContext::Global,
			allow_repeat: false,
			callback: Some(Box::new(move || match pause_session.state() {
				TrainingState::Running => {
					log_enqueue(pause_session.pause(0), "pause");
				}
				TrainingState::Paused => {
					log_enqueue(pause_session.resume(0), "resume");
				}
				_ => {}
			})),
		});
		let stop_session = session.clone();
		input.register_action(KeyAction {
			name: "training-stop".into(),
			binding: binding(Key::S),
			context: InputContext::Global,
			allow_repeat: false,
			callback: Some(Box::new(move || {
				log_enqueue(stop_session.stop(0), "stop");
			})),
		});
		let checkpoint_session = session.clone();
		input.register_action(KeyAction {
			name: "training-checkpoint".into(),
			binding: binding(Key::C),
			context: InputContext::Global,
			allow_repeat: false,
			callback: Some(Box::new(move || {
				log_enqueue(checkpoint_session.checkpoint(0), "checkpoint");
			})),
		});
		let evaluate_session = session.clone();
		input.register_action(KeyAction {
			name: "training-evaluate".into(),
			binding: binding(Key::E),
			context: InputContext::Global,
			allow_repeat: false,
			callback: Some(Box::new(move || {
				log_enqueue(evaluate_session.evaluate(0), "evaluate");
			})),
		});
		crate::log_info!(
			crate::LogComponent::UI,
			"OaTrainingViewer: Space=pause/resume · C=checkpoint · E=evaluate · S=stop"
		);
		Self {
			session: session.clone(),
			config,
			input,
			snapshot: None,
			series: Vec::new(),
			last_result_sequence: 0,
			viewer_frame_ms: 0.0,
			metric_columns: 0,
			selected_metric: 0,
			compact_tab: 0,
			preview_split_ratio: 0.60,
			preview: Mutex::new(PreviewState::default()),
			imgui: Context::new("TrainingDashboard"),
			font: None,
		}
	}

	/// Publish one preview frame; an incomplete producer event defers
	/// promotion until the next `update` observes completion.
	///
	/// # Errors
	///
	/// Returns [`ErrorKind::InvalidArgument`] when the frame has no texture.
	///
	/// [`ErrorKind::InvalidArgument`]: crate::ErrorKind::InvalidArgument
	pub fn publish_preview(&self, frame: TrainingPreviewFrame) -> Result<()> {
		if frame.texture.is_none() {
			return Err(Error::invalid_argument(
				"OaTrainingViewer preview requires a valid texture",
			));
		}
		self
			.preview
			.lock()
			.unwrap_or_else(std::sync::PoisonError::into_inner)
			.pending = Some(frame);
		Ok(())
	}

	/// Return the normalized dashboard configuration.
	#[must_use]
	pub const fn config(&self) -> &TrainingViewerConfig {
		&self.config
	}

	/// Return the latest session snapshot observed by the dashboard.
	#[must_use]
	pub fn latest_snapshot(&self) -> Option<TrainingSessionSnapshot> {
		self.snapshot.clone()
	}

	/// Return the latest promoted preview frame, if any.
	#[must_use]
	pub fn latest_preview(&self) -> Option<TrainingPreviewFrame> {
		self
			.preview
			.lock()
			.unwrap_or_else(std::sync::PoisonError::into_inner)
			.current
			.clone()
	}

	/// Return the number of retained metric series.
	#[must_use]
	pub fn metric_series_count(&self) -> u32 {
		self.series.len() as u32
	}

	/// Return the retained sample count for the series named `name`.
	#[must_use]
	pub fn metric_sample_count(&self, name: &str) -> u32 {
		self
			.series
			.iter()
			.find(|series| series.name == name)
			.map_or(0, |series| series.values.len() as u32)
	}

	fn find_series(&mut self, name: &str) -> Option<&mut Series> {
		self.series.iter_mut().find(|series| series.name == name)
	}

	fn append_series(&mut self, name: &str, value: f64, color: Color) {
		if !value.is_finite() {
			return;
		}
		if self.find_series(name).is_none() {
			if self.series.len() >= self.config.max_metric_plots as usize {
				return;
			}
			self.series.push(Series {
				name: name.to_owned(),
				values: Vec::new(),
				color,
				expanded: true,
			});
		}
		let capacity = self.config.history_capacity.max(2) as usize;
		if let Some(series) = self.find_series(name) {
			series.values.push(value as f32);
			if series.values.len() > capacity {
				let excess = series.values.len() - capacity;
				series.values.drain(..excess);
			}
		}
	}

	fn append_snapshot(&mut self, snapshot: &TrainingSessionSnapshot) {
		let new_step = self
			.snapshot
			.as_ref()
			.is_none_or(|previous| snapshot.step != previous.step);
		if new_step && snapshot.step > 0 {
			self.append_series("loss", f64::from(snapshot.loss), Color::accent());
			if self.config.show_gpu_timing {
				self.append_series("gpu_ms", snapshot.gpu_ms, Color::new(0.70, 0.46, 0.96, 1.0));
			}
			if self.config.show_wall_timing {
				self.append_series("wall_ms", snapshot.wall_ms, Color::warning());
			}
			let colors = [
				Color::success(),
				Color::new(0.30, 0.72, 0.94, 1.0),
				Color::new(0.95, 0.43, 0.36, 1.0),
				Color::new(0.85, 0.67, 0.24, 1.0),
				Color::new(0.55, 0.78, 0.42, 1.0),
			];
			for (index, metric) in snapshot.metrics.iter().enumerate() {
				self.append_series(&metric.name, metric.value, colors[index % colors.len()]);
			}
		}
		self.snapshot = Some(snapshot.clone());
	}

	fn poll_results(&mut self) {
		for result in self.session.results_after(self.last_result_sequence) {
			self.last_result_sequence = self.last_result_sequence.max(result.sequence);
		}
	}
}

fn state_name(state: TrainingState) -> &'static str {
	match state {
		TrainingState::Running => "RUNNING",
		TrainingState::Paused => "PAUSED",
		TrainingState::Stopping => "STOPPING",
		TrainingState::Completed => "COMPLETED",
		TrainingState::Failed => "FAILED",
	}
}

fn state_color(state: TrainingState) -> Color {
	match state {
		TrainingState::Running | TrainingState::Completed => Color::success(),
		TrainingState::Paused | TrainingState::Stopping => Color::warning(),
		TrainingState::Failed => Color::error(),
	}
}

fn to_abgr(c: Color) -> u32 {
	col_from_f32([c.r, c.g, c.b, c.a])
}

fn log_enqueue(result: Result<u64>, name: &str) {
	if let Err(error) = result {
		crate::log_warn!(
			crate::LogComponent::UI,
			"OaTrainingViewer {name} rejected: {error}"
		);
	}
}

/// Draw an auto-scaled metric line plot (horizontal gridlines, optional
/// filled area under the curve, and anti-aliased series polyline) directly
/// into the active ImGui draw list.
fn draw_metric_plot(
	frame: &mut Frame<'_>,
	rect: Rect,
	values: &[f32],
	color: u32,
	fill: bool,
	scale: f32,
	font: &Font,
) {
	if values.is_empty() || rect.width() < 4.0 || rect.height() < 4.0 {
		return;
	}
	let bg = col_from_f32([0.025, 0.025, 0.025, 1.0]);
	let grid = col_from_f32([1.0, 1.0, 1.0, 0.07]);
	frame.filled_rect(rect, font.white, bg);
	for step in 1..4 {
		let y = (rect.min[1] + rect.height() * (step as f32 / 4.0)).round();
		frame.line([rect.min[0], y], [rect.max[0], y], grid, 1.0, font.white);
	}

	let mut min_v = f32::INFINITY;
	let mut max_v = f32::NEG_INFINITY;
	for &v in values {
		if v.is_finite() {
			min_v = min_v.min(v);
			max_v = max_v.max(v);
		}
	}
	if !min_v.is_finite() || !max_v.is_finite() {
		return;
	}
	let span = (max_v - min_v).max(1e-6);
	let pad = (4.0 * scale).round();
	let inner_min_x = rect.min[0] + pad;
	let inner_max_x = (rect.max[0] - pad).max(inner_min_x + 1.0);
	let inner_min_y = rect.min[1] + pad;
	let inner_max_y = (rect.max[1] - pad).max(inner_min_y + 1.0);
	let inner_w = inner_max_x - inner_min_x;
	let inner_h = inner_max_y - inner_min_y;

	let count = values.len();
	let mut pts = Vec::with_capacity(count);
	for (i, &v) in values.iter().enumerate() {
		let t = if count <= 1 {
			0.5
		} else {
			i as f32 / (count - 1) as f32
		};
		let norm = if (max_v - min_v).abs() < 1e-6 {
			0.5
		} else {
			((v - min_v) / span).clamp(0.0, 1.0)
		};
		pts.push([inner_min_x + t * inner_w, inner_max_y - norm * inner_h]);
	}

	if fill && pts.len() >= 2 {
		let fill_col = mul_alpha(color, 0.22);
		for seg in pts.windows(2) {
			let quad = [
				seg[0],
				seg[1],
				[seg[1][0], inner_max_y],
				[seg[0][0], inner_max_y],
			];
			frame.convex_poly_filled(&quad, fill_col, font.white);
		}
	}

	if pts.len() == 1 {
		frame.circle_filled(pts[0], (2.5 * scale).max(2.0), color, 10, font.white);
	} else {
		frame.polyline(&pts, color, false, (1.75 * scale).max(1.2), font.white);
	}
}

impl ViewerLiveSource for TrainingViewerSource {
	fn capabilities(&self) -> ViewerLiveCapabilities {
		ViewerLiveCapabilities {
			receives_events: true,
			..ViewerLiveCapabilities::default()
		}
	}

	fn open(&mut self, _runtime: &Runtime) -> Result<()> {
		if let Some(snapshot) = self.session.latest_snapshot() {
			self.append_snapshot(&snapshot);
		}
		Ok(())
	}

	fn on_event(&mut self, event: &InputEvent) -> Result<()> {
		match event.kind {
			InputEventKind::WindowBlur => self.imgui.cancel_pointer(),
			InputEventKind::MouseMove => {
				self.imgui.pointer_position([event.mouse_x, event.mouse_y]);
			}
			InputEventKind::MouseDown => {
				if let Some(btn) = mouse_button(event.button) {
					self.imgui.pointer_position([event.mouse_x, event.mouse_y]);
					self.imgui.mouse_button(btn, true);
				}
			}
			InputEventKind::MouseUp => {
				if let Some(btn) = mouse_button(event.button) {
					self.imgui.pointer_position([event.mouse_x, event.mouse_y]);
					self.imgui.mouse_button(btn, false);
				}
			}
			InputEventKind::MouseScroll => {
				self.imgui.pointer_position([event.mouse_x, event.mouse_y]);
				self.imgui.mouse_wheel([event.scroll_x, event.scroll_y]);
			}
			InputEventKind::KeyDown if event.key == Key::Escape => {
				self.imgui.key_event(ImguiKey::Escape, true);
			}
			InputEventKind::KeyUp if event.key == Key::Escape => {
				self.imgui.key_event(ImguiKey::Escape, false);
			}
			_ => {}
		}
		self.input.dispatch(event);
		Ok(())
	}

	fn update(&mut self, delta_ms: f32) -> Result<()> {
		if !delta_ms.is_finite() || delta_ms < 0.0 {
			return Err(Error::invalid_argument(
				"TrainingViewerSource::update requires a finite non-negative delta",
			));
		}
		if delta_ms > 0.0 {
			self.viewer_frame_ms = if self.viewer_frame_ms <= 0.0 {
				delta_ms
			} else {
				self.viewer_frame_ms * 0.90 + delta_ms * 0.10
			};
		}
		if let Some(snapshot) = self.session.latest_snapshot() {
			let changed = self.snapshot.as_ref().is_none_or(|previous| {
				snapshot.step != previous.step
					|| snapshot.revision != previous.revision
					|| snapshot.state != previous.state
			});
			if changed {
				self.append_snapshot(&snapshot);
			}
		}
		{
			let mut preview = self
				.preview
				.lock()
				.unwrap_or_else(std::sync::PoisonError::into_inner);
			if preview
				.pending
				.as_ref()
				.is_some_and(|frame| frame.completion.is_complete().unwrap_or(false))
			{
				preview.current = preview.pending.take();
			}
		}
		self.poll_results();
		Ok(())
	}

	#[allow(clippy::too_many_lines)]
	fn render(&mut self, ui: &mut Ui<'_>, width: u32, height: u32) -> Result<()> {
		if width > i32::MAX as u32 || height > i32::MAX as u32 {
			return Err(Error::invalid_argument(
				"TrainingViewerSource::render extent exceeds signed UI coordinates",
			));
		}
		let content_scale = ui.content_scale();
		let px = |logical: f32| (logical * content_scale).round().max(1.0);
		let (w, h) = (width as f32, height as f32);
		if w < px(320.0) || h < px(240.0) {
			return Ok(());
		}

		let base_font_size = px(13.0).max(9.0);
		let title_size = px(18.0).max(11.0);
		let timing_size = px(11.0).max(8.0);
		let font_owner = ui.imgui_font(&mut self.font, base_font_size)?;
		let font = &font_owner.font;
		let style = Style::dark_modern().scaled(content_scale);
		self.imgui.set_font_size(base_font_size);
		self.imgui.set_style(style.clone());
		self.imgui.set_scrollbar_style(Some(ScrollbarStyle {
			white: font.white,
			bg: style.colors.scrollbar_bg,
			grab: style.colors.scrollbar_grab,
			grab_hovered: style.colors.scrollbar_grab_hovered,
			grab_active: style.colors.scrollbar_grab_active,
			size: style.scrollbar_size,
			padding: (2.0 * content_scale).round().max(1.0),
			grab_min: (24.0 * content_scale).round(),
			scroll_by_page: true,
			gap: 0.0,
			show_arrows: false,
			vertical_top_inset: 0.0,
		}));

		let preview = self
			.preview
			.lock()
			.unwrap_or_else(std::sync::PoisonError::into_inner)
			.current
			.clone();
		let preview_tex = if self.config.show_preview {
			preview.as_ref().and_then(|f| f.texture.clone())
		} else {
			None
		};
		let preview_available = preview_tex.is_some();

		let display = Display {
			origin: [0.0; 2],
			size: [w, h],
			framebuffer_scale: [1.0; 2],
		};
		let full_clip = Rect::new([0.0; 2], [w, h]);
		let mut frame = self.imgui.frame(display, full_clip);

		let margin = px(20.0);
		let gap = px(14.0);
		let header_h = px(108.0);
		let header = Rect::new([margin, margin], [w - margin, margin + header_h]);
		let card_bg = col_from_f32([0.045, 0.045, 0.045, 1.0]);
		let preview_bg = col_from_f32([0.025, 0.025, 0.025, 1.0]);
		let border_col = col_from_f32([1.0, 1.0, 1.0, 0.10]);

		// Header card + left status stripe.
		frame.filled_rect(header, font.white, card_bg);
		frame.rect_stroke(header, border_col, 0.0, RoundCorners::NONE, 1.0, font.white);

		let default_snapshot = TrainingSessionSnapshot {
			revision: 0,
			state: TrainingState::Running,
			step: 0,
			epoch: 0,
			learning_rate: 0.0,
			loss: 0.0,
			gpu_ms: 0.0,
			wall_ms: 0.0,
			metrics: Vec::new(),
		};
		let snapshot = self.snapshot.clone().unwrap_or(default_snapshot);
		let status_color = to_abgr(state_color(snapshot.state));
		frame.filled_rect(
			Rect::new(header.min, [header.min[0] + px(6.0), header.max[1]]),
			font.white,
			status_color,
		);

		let title_rect = Rect::new(
			[header.min[0] + px(22.0), header.min[1] + px(10.0)],
			[
				(header.max[0] - px(210.0)).max(header.min[0] + px(40.0)),
				header.min[1] + px(34.0),
			],
		);
		frame.label_ellipsis(
			&self.config.title,
			font,
			title_size,
			title_rect,
			[0.0, 0.5],
			col_from_f32([0.96, 0.96, 0.96, 1.0]),
		);

		// Metric-column layout selector combo on top-right of header.
		let col_labels = ["Auto", "1 column", "2 columns"];
		let cur_label = col_labels[self.metric_columns.min(col_labels.len() - 1)];
		let combo_w = px(174.0);
		let combo_x = (header.max[0] - combo_w - px(20.0)).max(header.min[0] + px(22.0));
		frame.set_cursor_pos([combo_x, header.min[1] + px(8.0)]);
		frame.set_next_item_width(combo_w);
		frame.with_combo(
			"##metrics_layout",
			cur_label,
			font,
			base_font_size,
			|frame| {
				for (idx, &opt) in col_labels.iter().enumerate() {
					if frame.selectable(
						opt,
						self.metric_columns == idx,
						SelectableFlags::NONE,
						[0.0, 0.0],
						font,
						base_font_size,
					) {
						self.metric_columns = idx;
						frame.close_current_popup();
					}
				}
			},
		);
		frame.set_item_tooltip(
			"Choose responsive, one-column, or two-column metric cards.",
			font,
			base_font_size,
		);

		let summary = format!(
			"{}   step {}   epoch {}   loss {:.6}   lr {:.6}",
			state_name(snapshot.state),
			snapshot.step,
			snapshot.epoch,
			f64::from(snapshot.loss),
			f64::from(snapshot.learning_rate),
		);
		let summary_rect = Rect::new(
			[header.min[0] + px(22.0), header.min[1] + px(40.0)],
			[header.max[0] - px(22.0), header.min[1] + px(60.0)],
		);
		frame.label_ellipsis(
			&summary,
			font,
			base_font_size,
			summary_rect,
			[0.0, 0.5],
			status_color,
		);

		let fps = if self.viewer_frame_ms > 0.0 {
			1000.0 / self.viewer_frame_ms
		} else {
			0.0
		};
		let timing = format!(
			"GPU {:.3} ms   wall {:.3} ms   viewer {:.1} FPS   Space pause/resume   C checkpoint   E evaluate   S stop",
			snapshot.gpu_ms,
			snapshot.wall_ms,
			f64::from(fps),
		);
		let timing_rect = Rect::new(
			[header.min[0] + px(22.0), header.min[1] + px(70.0)],
			[header.max[0] - px(22.0), header.min[1] + px(88.0)],
		);
		frame.label_ellipsis(
			&timing,
			font,
			timing_size,
			timing_rect,
			[0.0, 0.5],
			col_from_f32([0.68, 0.68, 0.68, 1.0]),
		);

		// Compact tabs (< 720px) or horizontal split preview (>= 720px).
		let show_split_preview = w >= px(720.0) && preview_available;
		let compact_tabs = w < px(720.0) && preview_available;
		let mut plot_top = header.max[1] + gap;
		if compact_tabs {
			let tab_h = px(28.0);
			let bar_rect = Rect::new([margin, plot_top], [w - margin, plot_top + tab_h]);
			frame.with_tab_bar_rect(
				"##training-compact-tabs",
				bar_rect,
				TabBarFlags::NONE,
				px(84.0),
				font,
				|frame| {
					let m = frame.tab_item_ex(
						"metrics",
						None,
						Some(self.compact_tab == 0),
						true,
						font,
						base_font_size,
					);
					if m.pressed {
						self.compact_tab = 0;
					}
					let p = frame.tab_item_ex(
						"preview",
						None,
						Some(self.compact_tab == 1),
						true,
						font,
						base_font_size,
					);
					if p.pressed {
						self.compact_tab = 1;
					}
				},
			);
			plot_top += tab_h + gap;
		}

		let available_h = (h - plot_top - margin).max(px(80.0));
		let mut plot_viewport = Rect::new([margin, plot_top], [w - margin, plot_top + available_h]);
		let mut preview_panel = Rect::new([0.0; 2], [0.0; 2]);

		if compact_tabs && self.compact_tab == 1 {
			frame.filled_rect(plot_viewport, font.white, preview_bg);
			if preview_tex.is_some() {
				frame.image(plot_viewport, PREVIEW_TEX_ID);
			}
			frame.rect_stroke(
				plot_viewport,
				border_col,
				0.0,
				RoundCorners::NONE,
				1.0,
				font.white,
			);
		} else {
			if show_split_preview {
				let split = frame.splitter(
					"##training-content-split",
					plot_viewport,
					SplitAxis::Horizontal,
					&mut self.preview_split_ratio,
					px(10.0),
					px(300.0),
					px(280.0),
					px(4.0),
					font,
				);
				plot_viewport = split.first;
				preview_panel = split.second;
				if split.hovered || split.held {
					frame.set_item_tooltip("Drag to resize metrics and preview.", font, base_font_size);
				}
			}

			let plot_count = self.series.len().min(self.config.max_metric_plots as usize);
			let columns = if self.metric_columns == 0 {
				if plot_viewport.width() >= px(760.0) {
					2
				} else {
					1
				}
			} else {
				self.metric_columns.clamp(1, 2)
			};
			let rows = plot_count.div_ceil(columns).max(1);
			let plot_height = if rows <= 1 {
				available_h
			} else {
				(available_h * 3.0 / 7.0).clamp(px(128.0), px(240.0))
			};

			frame.set_cursor_pos(plot_viewport.min);
			frame.with_child(
				"##training-metrics",
				[plot_viewport.width(), plot_viewport.height()],
				|frame| {
					let avail_w = frame.content_region_avail()[0].max(1.0);
					let plot_w = ((avail_w - gap * (columns - 1) as f32) / columns as f32).max(1.0);
					if plot_count > 0 {
						let mut clipper = ListClipper::new(rows, plot_height + gap);
						while let Some(range) = clipper.step(frame) {
							for row in range {
								let row_top = frame.cursor_pos()[1];
								let row_left = frame.cursor_pos()[0];
								for col in 0..columns {
									let idx = row * columns + col;
									if idx >= plot_count {
										break;
									}
									let card_x = row_left + col as f32 * (plot_w + gap);
									let card_rect =
										Rect::new([card_x, row_top], [card_x + plot_w, row_top + plot_height]);
									let (color, latest, samples, name, expanded) = {
										let s = &self.series[idx];
										(
											to_abgr(s.color),
											s.values.last().copied().unwrap_or(0.0),
											s.values.len(),
											s.name.clone(),
											s.expanded,
										)
									};
									frame.filled_rect(card_rect, font.white, card_bg);
									frame.rect_stroke(
										card_rect,
										border_col,
										0.0,
										RoundCorners::NONE,
										1.0,
										font.white,
									);

									let pad = px(8.0);
									let inner_w = (plot_w - pad * 2.0).max(1.0);
									frame.set_cursor_pos([card_rect.min[0] + pad, card_rect.min[1] + px(6.0)]);
									frame.set_next_item_width(inner_w);
									let mut tflags = TreeNodeFlags::OPEN_ON_ARROW.or(TreeNodeFlags::SPAN_AVAIL_WIDTH);
									if expanded {
										tflags = tflags.or(TreeNodeFlags::DEFAULT_OPEN);
									}
									if self.selected_metric == idx as i32 {
										tflags = tflags.or(TreeNodeFlags::SELECTED);
									}
									let open_now = frame.tree_node_ex(
										&format!("{name}##metric_{idx}"),
										tflags,
										font,
										base_font_size,
									);
									if frame.is_item_clicked(crate::imgui::MouseButton::Left) {
										self.selected_metric = idx as i32;
									}
									self.series[idx].expanded = open_now;

									let prop_rect = Rect::new(
										[card_rect.min[0] + pad, card_rect.min[1] + px(34.0)],
										[card_rect.max[0] - pad, card_rect.min[1] + px(56.0)],
									);
									if idx & 1 != 0 {
										frame.filled_rect(prop_rect, font.white, col_from_f32([1.0, 1.0, 1.0, 0.03]));
									}
									frame.label(
										"latest",
										font,
										timing_size,
										prop_rect,
										[0.0, 0.5],
										col_from_f32([0.68, 0.68, 0.68, 1.0]),
									);
									frame.label_ellipsis(
										&format!("{latest:.6} · {samples} samples"),
										font,
										timing_size,
										prop_rect,
										[1.0, 0.5],
										style.colors.text,
									);

									if open_now && samples > 0 {
										let graph = Rect::new(
											[card_rect.min[0] + pad, card_rect.min[1] + px(62.0)],
											[card_rect.max[0] - pad, card_rect.max[1] - pad],
										);
										draw_metric_plot(
											frame,
											graph,
											&self.series[idx].values,
											color,
											idx == 0,
											content_scale,
											font,
										);
									}
								}
								frame.set_cursor_pos([row_left, row_top]);
								frame.dummy([avail_w, plot_height + gap]);
							}
						}
					}
				},
			);

			if show_split_preview {
				frame.filled_rect(preview_panel, font.white, preview_bg);
				if preview_tex.is_some() {
					frame.image(preview_panel, PREVIEW_TEX_ID);
				}
				frame.rect_stroke(
					preview_panel,
					border_col,
					0.0,
					RoundCorners::NONE,
					1.0,
					font.white,
				);
			}
		}

		let font_tex = font.white.texture;
		ui.imgui_draw(frame.finish(), |id| {
			if id == font_tex {
				Some((&font_owner.texture, false))
			} else if id == PREVIEW_TEX_ID {
				preview_tex.as_ref().map(|tex| (tex, false))
			} else {
				None
			}
		})?;
		Ok(())
	}

	fn close(&mut self) -> Result<()> {
		Ok(())
	}
}
