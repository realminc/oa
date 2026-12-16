//! Native Dear ImGui Animation Timeline & Maya-style Dual-Handle Range Slider
//! pane for `oa edit`.
//!
//! Donor reference: `editor/Source/Private/Editor/Ui/Panel/TimelinePanel.cpp`,
//! upgraded to OA's Dark Modern native ImGui style with:
//! - Transport controls (`|<`, `<`, Play/Pause, `>`, `>|`), loop mode, speed,
//!   smooth/snap interpolation toggle, and multi-clip selector
//! - Interactive frame ruler with shaded playback band, adaptive ticks,
//!   keyframe markers, and pointer-captured playhead scrubbing with frame badge
//! - 5-column Maya-style dual-handle Playback Range Slider (`AnimStart`,
//!   `PlaybackStart`, interactive dual-handle/pan bar, `PlaybackEnd`, `AnimEnd`)

use oa::{
	Error, InputEvent, InputEventKind, Key as InputKey, Result,
	anim::PlaybackLoopMode,
	ui::{
		PixelRect, Ui, UiCursor, UiIcon,
		imgui::{
			BakedFont, Context, Display, Key as WidgetKey, MouseButton, MouseCursor, Rect, RoundCorners,
			SelectableFlags, SliderFlags, Style, WidgetTextInput, hex_rgba, mouse_button,
		},
	},
};

use crate::editor::controller::EditorState;

const SPEED_PRESETS: [f32; 5] = [0.25, 0.5, 1.0, 1.5, 2.0];

#[derive(Clone, Copy, PartialEq, Eq)]
enum DragMode {
	None,
	ScrubRuler,
	RangeLeft,
	RangeRight,
	RangePan,
}

#[derive(Default)]
struct RangeBarDrag {
	pan_anchor_x: f32,
	pan_start_lo: i32,
	pan_start_hi: i32,
	last_bar_click_at: Option<std::time::Instant>,
}

/// Persistent interaction state for the docked/detached Timeline pane.
pub(in crate::editor) struct ImguiTimeline {
	context: Context,
	font: Option<BakedFont>,
	icons: Option<BakedFont>,
	rect: PixelRect,
	ruler_rect: Rect,
	range_bar_rect: Rect,
	owns_press: bool,
	drag_mode: DragMode,
	range_drag: RangeBarDrag,
	hovered_pane: bool,
	text_input: WidgetTextInput,
	cached_active_clips: Vec<usize>,
	cached_keyframes: Vec<i32>,
}

impl ImguiTimeline {
	pub(in crate::editor) fn new() -> Self {
		Self {
			context: Context::new("Timeline"),
			font: None,
			icons: None,
			rect: PixelRect::default(),
			ruler_rect: Rect::new([0.0; 2], [0.0; 2]),
			range_bar_rect: Rect::new([0.0; 2], [0.0; 2]),
			owns_press: false,
			drag_mode: DragMode::None,
			range_drag: RangeBarDrag::default(),
			hovered_pane: false,
			text_input: WidgetTextInput::default(),
			cached_active_clips: Vec::new(),
			cached_keyframes: Vec::new(),
		}
	}

	pub(in crate::editor) fn owns_press(&self) -> bool {
		self.owns_press || self.drag_mode != DragMode::None || self.context.has_open_popup()
	}

	pub(in crate::editor) fn has_open_popup(&self) -> bool {
		self.context.has_open_popup()
	}

	pub(in crate::editor) fn invalidate_keyframe_cache(&mut self) {
		self.cached_active_clips.clear();
		self.cached_keyframes.clear();
	}

	pub(in crate::editor) fn blur(&mut self) {
		self.text_input.blur(&mut self.context);
		self.owns_press = false;
		self.drag_mode = DragMode::None;
		self.hovered_pane = false;
	}

	pub(in crate::editor) fn pointer(&mut self, event: &InputEvent, permit_start: bool) {
		let pos = [event.mouse_x, event.mouse_y];
		let in_pane = self.rect.contains(pos[0], pos[1]) || self.context.has_open_popup();
		match event.kind {
			InputEventKind::MouseMove => {
				self.hovered_pane = self.rect.contains(pos[0], pos[1]);
				if in_pane || self.owns_press() {
					self.text_input.sync_modifiers(&mut self.context, event);
					self.context.pointer_position(pos);
				} else {
					self.context.pointer_position([f32::NEG_INFINITY; 2]);
				}
			}
			InputEventKind::MouseLeave => {
				self.hovered_pane = false;
				if !self.owns_press() {
					self.context.pointer_position([f32::NEG_INFINITY; 2]);
				}
			}
			InputEventKind::MouseDown if permit_start && in_pane => {
				if let Some(btn) = mouse_button(event.button) {
					self.context.pointer_position(pos);
					if btn == MouseButton::Left {
						self.text_input.press(&mut self.context, event);
					} else {
						self.text_input.sync_modifiers(&mut self.context, event);
						self.context.mouse_button(btn, true);
					}
					self.owns_press = true;
				}
			}
			InputEventKind::MouseDown if event.button == 1 => {
				// Commit the numeric edit on the next draw without taking the click.
				self.context.end_text_input();
			}
			InputEventKind::MouseUp if self.owns_press() || in_pane => {
				if let Some(btn) = mouse_button(event.button) {
					self.text_input.sync_modifiers(&mut self.context, event);
					self.context.pointer_position(pos);
					self.context.mouse_button(btn, false);
					if btn == MouseButton::Left {
						self.owns_press = false;
						self.drag_mode = DragMode::None;
					}
				}
			}
			InputEventKind::MouseScroll if in_pane => {
				self.text_input.sync_modifiers(&mut self.context, event);
				self.context.pointer_position(pos);
				self.context.mouse_wheel([event.scroll_x, event.scroll_y]);
			}
			InputEventKind::KeyDown | InputEventKind::KeyUp => {
				self.text_input.sync_modifiers(&mut self.context, event);
				if self.owns_press() && event.key == InputKey::Escape {
					self
						.context
						.key_event(WidgetKey::Escape, event.kind == InputEventKind::KeyDown);
				}
			}
			_ => {}
		}
	}

	pub(in crate::editor) fn text_event(
		&mut self,
		event: &InputEvent,
		clipboard: impl FnOnce() -> Option<String>,
	) -> bool {
		self
			.text_input
			.handle(&mut self.context, event, true, clipboard)
	}

	pub(in crate::editor) fn take_clipboard_write(&mut self) -> Option<String> {
		self.context.take_clipboard_write()
	}

	/// Render the complete Timeline panel into `rect` and apply edits directly to `state`.
	pub(in crate::editor) fn draw(
		&mut self,
		ui: &mut Ui<'_>,
		rect: PixelRect,
		state: &mut EditorState,
	) -> Result<()> {
		self.rect = rect;
		let [width, height] = ui
			.compose_extent()
			.ok_or_else(|| Error::failed_precondition("Ui is closed"))?;
		let scale = ui.content_scale().max(0.5);
		if rect.w < 32 || rect.h < 32 {
			self.blur();
			return Ok(());
		}
		let font_size = (12.0 * scale).round().max(9.0);
		let small_font_size = (10.5 * scale).round().max(8.5);
		let icon_size = (13.0 * scale).round().max(10.0);
		let font_owner = ui.imgui_font(&mut self.font, font_size)?;
		let icon_owner = ui.imgui_icons(&mut self.icons, icon_size)?;
		let font = font_owner.font();
		let icons = icon_owner.font();

		// Refresh cached keyframe ticks across all concurrently active scene clips.
		let clip_count = state.view.asset.animation().clips.len();
		let active_clip = state
			.view
			.playback
			.active_clip()
			.min(clip_count.saturating_sub(1));
		let active_scene_clips = state.view.asset.animation().active_scene_clips(active_clip);
		if self.cached_active_clips != active_scene_clips {
			self.cached_active_clips = active_scene_clips.clone();
			let mut merged = Vec::new();
			let anim = state.view.asset.animation();
			for &idx in &active_scene_clips {
				if let Some(clip) = anim.clips.get(idx) {
					merged.extend(clip.keyframe_frames());
				}
			}
			merged.sort_unstable();
			merged.dedup();
			self.cached_keyframes = merged;
		}

		let display = Display {
			origin: [0.0; 2],
			size: [width as f32, height as f32],
			framebuffer_scale: [1.0; 2],
		};
		let style = Style::dark_modern().scaled(scale);
		self.context.set_font_size(font_size);
		self.context.set_style(style.clone());

		let panel_rect = Rect::new(
			[rect.x as f32, rect.y as f32],
			[rect.x as f32 + rect.w as f32, rect.y as f32 + rect.h as f32],
		);
		let mut frame = self.context.frame(display, panel_rect);
		let white = font.white_texel();

		// Derive every Timeline color directly from Style::dark_modern() so the
		// entire Editor UI shares one consistent palette (zero custom drift).
		let bg_col = style.colors.window_bg;
		let surface_col = style.colors.frame_bg;
		let border_col = style.colors.border;
		let text_col = style.colors.text;
		let muted_col = style.colors.text_disabled;
		let band_col = style.colors.window_bg;
		let key_col = style.colors.text;

		// Exact Viewport toolbar button colors (grey idle/hover, Dark Modern blue active).
		let btn_colors = [
			style.colors.button,
			style.colors.button_hovered,
			style.colors.button_active,
		];
		let btn_active_colors = [
			style.colors.button_active,
			style.colors.slider_grab_active,
			style.colors.button_active,
		];

		frame.filled_rect(panel_rect, white, bg_col);

		let pad_x = (6.0 * scale).round();
		let pad_y = (5.0 * scale).round();
		let gap = (4.0 * scale).round();
		let inner_l = panel_rect.min()[0] + pad_x;
		let inner_r = (panel_rect.max()[0] - pad_x).max(inner_l + 60.0);
		let inner_t = panel_rect.min()[1] + pad_y;
		let inner_b = (panel_rect.max()[1] - pad_y).max(inner_t + 24.0);
		let avail_w = inner_r - inner_l;

		let ctrl_h = (22.0 * scale).round();
		let range_h = ctrl_h;

		// ── Row 1: Transport & Clip Controls (square viewport-style buttons) ──
		let row1_y0 = inner_t;
		let row1_y1 = (row1_y0 + ctrl_h).min(inner_b);
		let mut cx = inner_l;
		let btn_w = ctrl_h;
		let play_btn_w = ctrl_h;

		let mut pose_changed = false;
		let mut clip_to_select: Option<usize> = None;
		let mut skel_clip_to_select: Option<(usize, Option<usize>)> = None;
		let mut reset_rest_requested = false;
		let mut requested_cursor: Option<UiCursor> = None;

		let has_clips = clip_count > 0;
		let playing = state.view.playback.is_playing();

		// |<  Jump to playback start
		let r_start = Rect::new([cx, row1_y0], [cx + btn_w, row1_y1]);
		if transport_btn(
			&mut frame,
			"tl_start",
			"|<",
			r_start,
			false,
			btn_colors,
			btn_active_colors,
			font,
			small_font_size,
			text_col,
			white,
		) {
			state.view.playback.jump_to_start();
			pose_changed = true;
		}
		frame.set_item_tooltip("Jump to Playback Start (Up / Home)", font, small_font_size);
		cx += btn_w + gap * 0.6;

		// <  Step back 1 frame
		let r_prev = Rect::new([cx, row1_y0], [cx + btn_w, row1_y1]);
		if transport_btn(
			&mut frame,
			"tl_prev",
			"<",
			r_prev,
			false,
			btn_colors,
			btn_active_colors,
			font,
			small_font_size,
			text_col,
			white,
		) {
			state.view.playback.step_backward();
			pose_changed = true;
		}
		frame.set_item_tooltip("Previous Frame (Left / ,)", font, small_font_size);
		cx += btn_w + gap * 0.6;

		// Play / Pause button with Lucide icon
		let r_play = Rect::new([cx, row1_y0], [cx + play_btn_w, row1_y1]);
		let play_colors = if playing {
			btn_active_colors
		} else {
			btn_colors
		};
		if frame.button("tl_play", r_play, white, play_colors) {
			state.view.playback.toggle_play();
			if !state.view.playback.is_playing() {
				pose_changed = true;
			}
		}
		let play_icon = if playing { UiIcon::Pause } else { UiIcon::Play };
		if let Some(ch) = char::from_u32(play_icon.imgui_codepoint()) {
			frame.icon_centered(ch, icons, icon_size, r_play, text_col);
		} else {
			frame.label(
				if playing { "||" } else { ">" },
				font,
				small_font_size,
				r_play,
				[0.5, 0.5],
				text_col,
			);
		}
		frame.set_item_tooltip("Play / Pause (Space)", font, small_font_size);
		cx += play_btn_w + gap * 0.6;

		// >  Step forward 1 frame
		let r_next = Rect::new([cx, row1_y0], [cx + btn_w, row1_y1]);
		if transport_btn(
			&mut frame,
			"tl_next",
			">",
			r_next,
			false,
			btn_colors,
			btn_active_colors,
			font,
			small_font_size,
			text_col,
			white,
		) {
			state.view.playback.step_forward();
			pose_changed = true;
		}
		frame.set_item_tooltip("Next Frame (Right / .)", font, small_font_size);
		cx += btn_w + gap * 0.6;

		// >|  Jump to playback end
		let r_end = Rect::new([cx, row1_y0], [cx + btn_w, row1_y1]);
		if transport_btn(
			&mut frame,
			"tl_end",
			">|",
			r_end,
			false,
			btn_colors,
			btn_active_colors,
			font,
			small_font_size,
			text_col,
			white,
		) {
			state.view.playback.jump_to_end();
			pose_changed = true;
		}
		frame.set_item_tooltip("Jump to Playback End (Down / End)", font, small_font_size);
		cx += btn_w + gap * 1.4;

		// Vertical separator matching Viewport toolbar's crisp 2px centered line.
		let sep_w = (8.0 * scale).round().max(1.0);
		let sep_rect = Rect::new([cx, row1_y0], [cx + sep_w, row1_y1]);
		let sep_x = ((sep_rect.min()[0] + sep_rect.max()[0]) * 0.5).round();
		frame.filled_rect(sep_rect, white, btn_colors[0]);
		frame.line(
			[sep_x, row1_y0 + 5.0 * scale],
			[sep_x, row1_y1 - 5.0 * scale],
			muted_col,
			(2.0 * scale).round().max(2.0),
			white,
		);
		cx += sep_w + gap;

		// Loop mode cycle button
		let loop_mode = state.view.playback.loop_mode();
		let loop_w = (68.0 * scale).round();
		if cx + loop_w < inner_r - 110.0 * scale {
			let r_loop = Rect::new([cx, row1_y0], [cx + loop_w, row1_y1]);
			if transport_btn(
				&mut frame,
				"tl_loop",
				loop_mode.label(),
				r_loop,
				loop_mode != PlaybackLoopMode::Once,
				btn_colors,
				btn_active_colors,
				font,
				small_font_size,
				text_col,
				white,
			) {
				state.view.playback.set_loop_mode(loop_mode.next());
			}
			frame.set_item_tooltip(
				"Cycle Loop Mode (Loop / Once / Ping-Pong)",
				font,
				small_font_size,
			);
			cx += loop_w + gap;
		}

		// Smooth / Snap toggle
		let snap_w = (54.0 * scale).round();
		if cx + snap_w < inner_r - 110.0 * scale {
			let snap = state.view.playback.snap_to_frames();
			let r_snap = Rect::new([cx, row1_y0], [cx + snap_w, row1_y1]);
			if transport_btn(
				&mut frame,
				"tl_snap",
				if snap { "Snap" } else { "Smooth" },
				r_snap,
				snap,
				btn_colors,
				btn_active_colors,
				font,
				small_font_size,
				text_col,
				white,
			) {
				state.view.playback.set_snap_to_frames(!snap);
				pose_changed = true;
			}
			frame.set_item_tooltip(
				"Toggle Sub-Frame Interpolation vs Whole-Frame Stepping",
				font,
				small_font_size,
			);
			cx += snap_w + gap;
		}

		// Playback speed cycle button
		let speed_w = (44.0 * scale).round();
		if cx + speed_w < inner_r - 110.0 * scale {
			let cur_speed = state.view.playback.speed();
			let speed_label = if (cur_speed - cur_speed.round()).abs() < 0.01 {
				format!("{}x", cur_speed.round() as i32)
			} else {
				format!("{cur_speed:.2}x")
			};
			let r_speed = Rect::new([cx, row1_y0], [cx + speed_w, row1_y1]);
			if transport_btn(
				&mut frame,
				"tl_speed",
				&speed_label,
				r_speed,
				(cur_speed - 1.0).abs() > 0.01,
				btn_colors,
				btn_active_colors,
				font,
				small_font_size,
				text_col,
				white,
			) {
				let next_idx = SPEED_PRESETS
					.iter()
					.position(|&s| (s - cur_speed).abs() < 0.05)
					.map_or(2, |i| (i + 1) % SPEED_PRESETS.len());
				state.view.playback.set_speed(SPEED_PRESETS[next_idx]);
			}
			frame.set_item_tooltip(
				"Cycle Playback Speed (0.25x / 0.5x / 1x / 1.5x / 2x)",
				font,
				small_font_size,
			);
			cx += speed_w + gap;
		}

		// Context-aware clip selector combo:
		// - When a skeleton is selected (or only one skeleton exists), scopes strictly to that rig.
		// - When multiple skeletons exist and none is focused, displays "Scene (N rigs)" and lets
		//   you adjust each rig's active clip independently without overriding other skeletons.
		let clip_w = (168.0 * scale)
			.round()
			.min((inner_r - cx - 220.0 * scale).max(0.0));
		if has_clips && clip_w >= 84.0 * scale {
			let anim = state.view.asset.animation();
			let skel_count = anim.skeletons.len();
			let selected_skel = state
				.selected
				.node()
				.and_then(|idx| anim.skeleton_for_node(state.view.asset.scene(), idx));
			let focused_skel = selected_skel.or_else(|| (skel_count == 1).then_some(0));

			let preview: String = if let Some(si) = focused_skel
				&& !anim.clips_for_skeleton(si).is_empty()
			{
				let skel_name = anim.skeletons[si].skeleton.name();
				match anim.skeleton_active_clip(si) {
					Some(ci) => anim
						.clips
						.get(ci)
						.map_or_else(|| format!("{skel_name} (Rest)"), |c| c.name.clone()),
					None => format!("{skel_name} (Rest)"),
				}
			} else if skel_count > 1 {
				format!("Scene ({skel_count} rigs)")
			} else {
				anim
					.clips
					.get(active_clip)
					.map_or_else(|| "Clip".to_owned(), |c| c.name.clone())
			};

			// Snapshot dropdown data before borrowing `frame`.
			struct RigClipsEntry {
				skel_idx: usize,
				rig_name: String,
				active: Option<usize>,
				clips: Vec<(usize, String)>,
			}
			let rig_entries: Vec<RigClipsEntry> = anim
				.skeletons
				.iter()
				.enumerate()
				.map(|(si, skel)| {
					let clips = anim
						.clips_for_skeleton(si)
						.into_iter()
						.map(|ci| (ci, anim.clips[ci].name.clone()))
						.collect();
					RigClipsEntry {
						skel_idx: si,
						rig_name: skel.skeleton.name().to_owned(),
						active: anim.skeleton_active_clip(si),
						clips,
					}
				})
				.collect();
			let all_clips: Vec<(usize, String)> = anim
				.clips
				.iter()
				.enumerate()
				.map(|(i, c)| (i, c.name.clone()))
				.collect();

			let r_clip = Rect::new([cx, row1_y0], [cx + clip_w, row1_y1]);
			frame.with_combo_in_rect(
				"##tl_clip",
				&preview,
				r_clip,
				font,
				small_font_size,
				|frame| {
					if let Some(si) = focused_skel
						&& let Some(entry) = rig_entries.get(si)
						&& !entry.clips.is_empty()
					{
						for (ci, name) in &entry.clips {
							let selected = entry.active == Some(*ci);
							if frame.selectable(
								&format!("{name}##sclip_{si}_{ci}"),
								selected,
								SelectableFlags::NONE,
								[0.0, 0.0],
								font,
								small_font_size,
							) {
								skel_clip_to_select = Some((si, Some(*ci)));
							}
						}
						if frame.selectable(
							&format!("Bind / Rest Pose##srest_{si}"),
							entry.active.is_none(),
							SelectableFlags::NONE,
							[0.0, 0.0],
							font,
							small_font_size,
						) {
							skel_clip_to_select = Some((si, None));
						}
						if skel_count > 1 {
							frame.separator(font);
							if frame.selectable(
								"Reset All Rigs to Rest##clip_rest_all",
								false,
								SelectableFlags::NONE,
								[0.0, 0.0],
								font,
								small_font_size,
							) {
								reset_rest_requested = true;
							}
						}
					} else if skel_count > 1 {
						for (pos, entry) in rig_entries.iter().enumerate() {
							let si = entry.skel_idx;
							if pos > 0 {
								frame.separator(font);
							}
							let header_rect = frame.item_rect([
								frame.content_region_avail()[0].max(60.0),
								small_font_size + 4.0,
							]);
							frame.label_ellipsis(
								&entry.rig_name,
								font,
								small_font_size,
								header_rect,
								[0.0, 0.5],
								muted_col,
							);
							for (ci, name) in &entry.clips {
								let selected = entry.active == Some(*ci);
								if frame.selectable(
									&format!("  {name}##mclip_{si}_{ci}"),
									selected,
									SelectableFlags::NONE,
									[0.0, 0.0],
									font,
									small_font_size,
								) {
									skel_clip_to_select = Some((si, Some(*ci)));
								}
							}
							if frame.selectable(
								&format!("  Bind / Rest Pose##mrest_{si}"),
								entry.active.is_none(),
								SelectableFlags::NONE,
								[0.0, 0.0],
								font,
								small_font_size,
							) {
								skel_clip_to_select = Some((si, None));
							}
						}
						frame.separator(font);
						if frame.selectable(
							"Reset All to Bind / Rest Pose##clip_rest",
							false,
							SelectableFlags::NONE,
							[0.0, 0.0],
							font,
							small_font_size,
						) {
							reset_rest_requested = true;
						}
					} else {
						for (idx, name) in &all_clips {
							let selected = *idx == active_clip;
							if frame.selectable(
								&format!("{name}##clip_{idx}"),
								selected,
								SelectableFlags::NONE,
								[0.0, 0.0],
								font,
								small_font_size,
							) {
								clip_to_select = Some(*idx);
							}
						}
						frame.separator(font);
						if frame.selectable(
							"Bind / Rest Pose##clip_rest",
							false,
							SelectableFlags::NONE,
							[0.0, 0.0],
							font,
							small_font_size,
						) {
							reset_rest_requested = true;
						}
					}
				},
			);
			cx += clip_w + gap;
		}

		// Right-aligned current frame numeric input + timecode + status indicator.
		let fps = state.view.playback.fps();
		let cur_sec = state.view.playback.evaluation_time_seconds().max(0.0);
		let dur_sec = state.view.playback.playback_duration_seconds().max(0.0);
		let status_text = if !has_clips {
			"No Clips"
		} else if playing {
			"Playing"
		} else {
			"Paused"
		};
		let time_str = format!("{cur_sec:05.2}s / {dur_sec:05.2}s · {fps:.0} fps");
		let time_w = font.line_width(&time_str, small_font_size) + 10.0 * scale;
		let status_w = font.line_width(status_text, small_font_size) + 20.0 * scale;
		let cur_field_w = (54.0 * scale).round();

		let mut rx = inner_r;
		if rx - status_w > cx + 8.0 {
			let r_status = Rect::new([rx - status_w, row1_y0], [rx, row1_y1]);
			let sq_col = if playing {
				style.colors.button_active
			} else if has_clips {
				muted_col
			} else {
				border_col
			};
			let sq = (5.0 * scale).round().max(4.0);
			let sq_y = ((row1_y0 + row1_y1 - sq) * 0.5).round();
			let sq_x = r_status.min()[0] + 4.0 * scale;
			frame.filled_rect(
				Rect::new([sq_x, sq_y], [sq_x + sq, sq_y + sq]),
				white,
				sq_col,
			);
			frame.label(
				status_text,
				font,
				small_font_size,
				Rect::new([sq_x + sq + 5.0 * scale, row1_y0], r_status.max()),
				[0.0, 0.5],
				if playing { text_col } else { muted_col },
			);
			rx -= status_w + gap;
		}
		if rx - time_w > cx + cur_field_w + 8.0 {
			let r_time = Rect::new([rx - time_w, row1_y0], [rx, row1_y1]);
			frame.label(
				&time_str,
				font,
				small_font_size,
				r_time,
				[1.0, 0.5],
				muted_col,
			);
			rx -= time_w + gap;
		}
		if rx - cur_field_w > cx + 4.0 {
			let r_cur = Rect::new([rx - cur_field_w, row1_y0], [rx, row1_y1]);
			let mut cur_f = state.view.playback.current_frame() as f32;
			let before = cur_f;
			let a_lo = state.view.playback.anim_start() as f32;
			let a_hi = state.view.playback.anim_end() as f32;
			let cur_id = frame.id("tl_cur_frame");
			if frame.input_f32_ctrl_drag_in_rect(
				cur_id,
				r_cur,
				&mut cur_f,
				0.25,
				a_lo,
				a_hi,
				0,
				SliderFlags::ALWAYS_CLAMP,
				font,
				small_font_size,
			) || (cur_f - before).abs() > 0.01
			{
				state.view.playback.set_playing(false);
				state.view.playback.set_frame(f64::from(cur_f.round()));
				pose_changed = true;
			}
			frame.rect_stroke(r_cur, border_col, 0.0, RoundCorners::NONE, 1.0, white);
			frame.set_item_tooltip(
				"Current Frame (click to type, Ctrl+drag to scrub)",
				font,
				small_font_size,
			);
		}

		// ── Row 2 (middle) & Row 3 (bottom) vertical allocation ───────────────
		// Guarantee the Frame Ruler / keyframe track is ALWAYS at least one button
		// tall (`ctrl_h`) so frames and keyframes can never be collapsed or hidden.
		let min_ruler_h = ctrl_h;
		let ruler_y0 = row1_y1 + gap;
		let max_ruler_y1_with_row3 = inner_b - range_h - gap;
		let (ruler_y1, row3_y0, row3_y1) = if max_ruler_y1_with_row3 >= ruler_y0 + min_ruler_h {
			(max_ruler_y1_with_row3, inner_b - range_h, inner_b)
		} else {
			let ry1 = (ruler_y0 + min_ruler_h).min(inner_b);
			(ry1, ry1 + gap, inner_b)
		};
		let ruler_rect = Rect::new([inner_l, ruler_y0], [inner_r, ruler_y1]);
		self.ruler_rect = ruler_rect;

		let anim_lo = state.view.playback.anim_start();
		let anim_hi = state.view.playback.anim_end();
		let pb_lo = state.view.playback.playback_start();
		let pb_hi = state.view.playback.playback_end();
		let cur_frame_f64 = state.view.playback.current_frame_f64();
		let span = (anim_hi - anim_lo).max(1);

		// Handle pointer interaction on the ruler.
		let mouse = frame.mouse_pos();
		let left_down = frame.is_mouse_down(MouseButton::Left);
		let left_clicked = frame.is_mouse_clicked(MouseButton::Left);
		let popup_open = frame.is_popup_open("##tl_clip");
		if !left_down {
			self.drag_mode = DragMode::None;
		}
		if left_clicked && ruler_rect.contains(mouse) && !popup_open {
			self.drag_mode = DragMode::ScrubRuler;
			state.view.playback.set_playing(false);
		}
		if self.drag_mode == DragMode::ScrubRuler && left_down {
			let rw = (ruler_rect.max()[0] - ruler_rect.min()[0]).max(1.0);
			let frac = ((mouse[0] - ruler_rect.min()[0]) / rw).clamp(0.0, 1.0);
			let raw = f64::from(anim_lo) + f64::from(frac) * f64::from(span);
			let target = if state.view.playback.snap_to_frames() {
				raw.round()
			} else {
				raw
			};
			state.view.playback.set_frame(target);
			pose_changed = true;
			requested_cursor = Some(UiCursor::ResizeHorizontal);
		}

		// Draw Frame Ruler (sharp square dark-grey track, zero rounding, zero blue).
		if ruler_rect.height() >= 4.0 {
			let rx0 = ruler_rect.min()[0];
			let ry0 = ruler_rect.min()[1];
			let rx1 = ruler_rect.max()[0];
			let ry1 = ruler_rect.max()[1];
			let rw = (rx1 - rx0).max(1.0);
			let px_per_frame = rw / span as f32;

			frame.filled_rect(ruler_rect, white, surface_col);
			frame.rect_stroke(ruler_rect, border_col, 0.0, RoundCorners::NONE, 1.0, white);

			// Shaded active playback range band (neutral grey).
			let x_pb0 = rx0 + (pb_lo.clamp(anim_lo, anim_hi) - anim_lo) as f32 * px_per_frame;
			let x_pb1 = rx0 + (pb_hi.clamp(anim_lo, anim_hi) - anim_lo) as f32 * px_per_frame;
			let pb_band = Rect::new([x_pb0.min(x_pb1), ry0 + 1.0], [x_pb0.max(x_pb1), ry1 - 1.0]);
			if pb_band.width() > 1.0 {
				frame.filled_rect(pb_band, white, band_col);
			}

			// Adaptive major/minor tick spacing so labels stay crisp and legible.
			let min_label_px = 42.0 * scale;
			let raw_major = (min_label_px / px_per_frame.max(0.01)).ceil() as i32;
			let major_every = [1, 2, 5, 10, 20, 25, 50, 100, 200, 500, 1000]
				.into_iter()
				.find(|&step| step >= raw_major)
				.unwrap_or(1000);
			let minor_every = if px_per_frame >= 6.0 * scale {
				1
			} else if major_every >= 10 {
				(major_every / 5).max(1)
			} else {
				major_every
			};

			let first_tick = ((anim_lo + minor_every - 1) / minor_every) * minor_every;
			let mut f_idx = first_tick.max(anim_lo);
			while f_idx <= anim_hi {
				let x = rx0 + (f_idx - anim_lo) as f32 * px_per_frame;
				let is_major = (f_idx % major_every) == 0 || f_idx == anim_lo || f_idx == anim_hi;
				let tick_h = if is_major {
					(8.0 * scale).min(ruler_rect.height() * 0.45)
				} else {
					(4.5 * scale).min(ruler_rect.height() * 0.28)
				};
				let tick_col = if is_major {
					muted_col
				} else {
					style.colors.button
				};
				frame.line([x, ry1 - tick_h], [x, ry1 - 1.0], tick_col, 1.0, white);
				if is_major && (x + 24.0 * scale) <= rx1 {
					let lbl = format!("{f_idx}");
					frame.label(
						&lbl,
						font,
						small_font_size,
						Rect::new(
							[x + 3.0 * scale, ry0 + 2.0 * scale],
							[
								rx1,
								(ry0 + 2.0 * scale + small_font_size + 4.0 * scale).min(ry1),
							],
						),
						[0.0, 0.0],
						muted_col,
					);
				}
				f_idx += minor_every;
			}

			// Keyframe tick markers along bottom edge of ruler (always visible, sub-pixel deduplicated).
			if !self.cached_keyframes.is_empty() {
				let k_h = (6.0 * scale).round().min(ruler_rect.height() * 0.35);
				let mut last_kx = f32::NEG_INFINITY;
				for &kf in &self.cached_keyframes {
					if kf < anim_lo || kf > anim_hi {
						continue;
					}
					let x = (rx0 + (kf - anim_lo) as f32 * px_per_frame).round();
					if (x - last_kx).abs() < 1.5 {
						continue;
					}
					last_kx = x;
					frame.line(
						[x, ry1 - k_h - 1.0],
						[x, ry1 - 1.0],
						key_col,
						(2.0 * scale).max(1.5),
						white,
					);
				}
			}

			// Playhead vertical line + sharp square frame badge (grey idle, Dark Modern blue active).
			let cur_clamped = cur_frame_f64.clamp(f64::from(anim_lo), f64::from(anim_hi));
			let play_x = rx0 + ((cur_clamped - f64::from(anim_lo)) as f32) * px_per_frame;
			let head_active = playing || self.drag_mode == DragMode::ScrubRuler;
			let head_line_col = if head_active {
				style.colors.button_active
			} else {
				text_col
			};
			let head_bg_col = if head_active {
				style.colors.button_active
			} else {
				style.colors.header_active
			};
			frame.line(
				[play_x, ry0],
				[play_x, ry1],
				head_line_col,
				(1.5 * scale).max(1.0),
				white,
			);

			let head_text = format!("{}", cur_clamped.round() as i32);
			let pill_w = (font.line_width(&head_text, small_font_size) + 8.0 * scale).max(20.0 * scale);
			let pill_h = (15.0 * scale)
				.round()
				.min((ruler_rect.height() - 2.0).max(8.0));
			let pill_x0 = (play_x - pill_w * 0.5).clamp(rx0 + 1.0, (rx1 - pill_w - 1.0).max(rx0 + 1.0));
			let pill_rect = Rect::new([pill_x0, ry0 + 1.0], [pill_x0 + pill_w, ry0 + 1.0 + pill_h]);
			frame.filled_rect(pill_rect, white, head_bg_col);
			frame.rect_stroke(
				pill_rect,
				head_line_col,
				0.0,
				RoundCorners::NONE,
				1.0,
				white,
			);
			frame.label(
				&head_text,
				font,
				small_font_size,
				pill_rect,
				[0.5, 0.5],
				if head_active {
					hex_rgba(0xFFFF_FFFF)
				} else {
					text_col
				},
			);
		}

		// ── Draw Row 3: Maya 5-Column Playback Range Slider ───────────────────
		if row3_y1 > row3_y0 + 8.0 && avail_w >= 160.0 * scale {
			let num_w = (54.0 * scale)
				.round()
				.min((avail_w * 0.14).max(36.0 * scale));
			let x0 = inner_l;
			let x1 = x0 + num_w + gap;
			let x_bar_l = x1 + num_w + gap;
			let x4 = inner_r - num_w;
			let x3 = x4 - gap - num_w;
			let x_bar_r = (x3 - gap).max(x_bar_l + 32.0 * scale);

			// 1. Anim Start
			let mut a0_f = state.view.playback.anim_start() as f32;
			let r_a0 = Rect::new([x0, row3_y0], [x0 + num_w, row3_y1]);
			let a0_id = frame.id("tl_anim_lo");
			if frame.input_f32_ctrl_drag_in_rect(
				a0_id,
				r_a0,
				&mut a0_f,
				0.5,
				-100_000.0,
				100_000.0,
				0,
				SliderFlags::ALWAYS_CLAMP,
				font,
				small_font_size,
			) {
				state.view.playback.set_anim_start(a0_f.round() as i32);
				pose_changed = true;
			}
			frame.rect_stroke(r_a0, border_col, 0.0, RoundCorners::NONE, 1.0, white);
			frame.set_item_tooltip("Animation Start Frame", font, small_font_size);

			// 2. Playback Start
			let mut pb0_f = state.view.playback.playback_start() as f32;
			let r_pb0 = Rect::new([x1, row3_y0], [x1 + num_w, row3_y1]);
			let pb0_id = frame.id("tl_pb_lo");
			if frame.input_f32_ctrl_drag_in_rect(
				pb0_id,
				r_pb0,
				&mut pb0_f,
				0.5,
				state.view.playback.anim_start() as f32,
				state.view.playback.anim_end() as f32,
				0,
				SliderFlags::ALWAYS_CLAMP,
				font,
				small_font_size,
			) {
				state.view.playback.set_playback_start(pb0_f.round() as i32);
			}
			frame.rect_stroke(r_pb0, border_col, 0.0, RoundCorners::NONE, 1.0, white);
			frame.set_item_tooltip("Playback Range Start", font, small_font_size);

			// 3. Maya Dual-Handle Playback Range Bar
			let bar_rect = Rect::new([x_bar_l, row3_y0], [x_bar_r, row3_y1]);
			self.range_bar_rect = bar_rect;
			if let Some(bar_cur) = draw_maya_range_bar(
				&mut self.drag_mode,
				&mut self.range_drag,
				&mut frame,
				bar_rect,
				state,
				&style,
				scale,
				white,
			) {
				requested_cursor = Some(bar_cur);
			}

			// 4. Playback End
			let mut pb1_f = state.view.playback.playback_end() as f32;
			let r_pb1 = Rect::new([x3, row3_y0], [x3 + num_w, row3_y1]);
			let pb1_id = frame.id("tl_pb_hi");
			if frame.input_f32_ctrl_drag_in_rect(
				pb1_id,
				r_pb1,
				&mut pb1_f,
				0.5,
				state.view.playback.anim_start() as f32,
				state.view.playback.anim_end() as f32,
				0,
				SliderFlags::ALWAYS_CLAMP,
				font,
				small_font_size,
			) {
				state.view.playback.set_playback_end(pb1_f.round() as i32);
			}
			frame.rect_stroke(r_pb1, border_col, 0.0, RoundCorners::NONE, 1.0, white);
			frame.set_item_tooltip("Playback Range End", font, small_font_size);

			// 5. Anim End
			let mut a1_f = state.view.playback.anim_end() as f32;
			let r_a1 = Rect::new([x4, row3_y0], [x4 + num_w, row3_y1]);
			let a1_id = frame.id("tl_anim_hi");
			if frame.input_f32_ctrl_drag_in_rect(
				a1_id,
				r_a1,
				&mut a1_f,
				0.5,
				state.view.playback.anim_start() as f32,
				100_000.0,
				0,
				SliderFlags::ALWAYS_CLAMP,
				font,
				small_font_size,
			) {
				state.view.playback.set_anim_end(a1_f.round() as i32);
				pose_changed = true;
			}
			frame.rect_stroke(r_a1, border_col, 0.0, RoundCorners::NONE, 1.0, white);
			frame.set_item_tooltip("Animation End Frame", font, small_font_size);
		}

		let frame_cursor = frame.mouse_cursor();
		ui.draw_imgui(frame, |id| {
			font_owner.resolve(id).or_else(|| icon_owner.resolve(id))
		})?;
		self.text_input.finish_frame(&self.context, ui, scale);
		if self.hovered_pane || self.owns_press() {
			let ui_cursor = requested_cursor.unwrap_or(match frame_cursor {
				MouseCursor::ResizeEW => UiCursor::ResizeHorizontal,
				_ => UiCursor::Default,
			});
			ui.set_cursor(ui_cursor);
		}

		// Apply deferred state mutations cleanly after draw.
		if reset_rest_requested {
			state.view.reset_animation_to_rest();
		} else if let Some((si, ci)) = skel_clip_to_select {
			state.view.select_skeleton_clip(si, ci);
			self.invalidate_keyframe_cache();
		} else if let Some(idx) = clip_to_select {
			state.view.select_animation_clip(idx);
			self.invalidate_keyframe_cache();
		} else if pose_changed {
			state.view.evaluate_current_animation();
		}
		Ok(())
	}
}

#[allow(clippy::too_many_arguments)]
fn draw_maya_range_bar(
	drag_mode: &mut DragMode,
	range_drag: &mut RangeBarDrag,
	frame: &mut oa::ui::imgui::Frame<'_>,
	bar: Rect,
	state: &mut EditorState,
	style: &Style,
	scale: f32,
	white: oa::ui::imgui::Texel,
) -> Option<UiCursor> {
	let anim_lo = state.view.playback.anim_start();
	let anim_hi = state.view.playback.anim_end();
	let pb_lo = state.view.playback.playback_start();
	let pb_hi = state.view.playback.playback_end();
	let span = (anim_hi - anim_lo).max(1) as f32;

	let bx0 = bar.min()[0];
	let by0 = bar.min()[1];
	let bx1 = bar.max()[0];
	let by1 = bar.max()[1];
	let width = (bx1 - bx0).max(1.0);
	let bar_h = (by1 - by0).max(1.0);
	let handle_size = bar_h.min(width * 0.25);
	let handle_half = handle_size * 0.5;
	let usable_x0 = bx0 + handle_half;
	let usable_w = (width - handle_size).max(1.0);

	let frame_to_x = |f: i32| {
		let t = ((f - anim_lo) as f32 / span).clamp(0.0, 1.0);
		usable_x0 + t * usable_w
	};

	let x_lo = frame_to_x(pb_lo);
	let x_hi = frame_to_x(pb_hi);
	let x_l = x_lo.min(x_hi);
	let x_h = x_lo.max(x_hi);

	let mouse = frame.mouse_pos();
	let hovered = bar.contains(mouse) && !frame.is_popup_open("##tl_clip");
	let left_down = frame.is_mouse_down(MouseButton::Left);
	let left_clicked = frame.is_mouse_clicked(MouseButton::Left);

	let near_left = hovered && (mouse[0] - x_l).abs() <= handle_half;
	let near_right = hovered && (mouse[0] - x_h).abs() <= handle_half;
	let in_middle = hovered && mouse[0] > x_l && mouse[0] < x_h && !near_left && !near_right;

	if left_clicked && hovered {
		let now = std::time::Instant::now();
		let is_double_click = range_drag
			.last_bar_click_at
			.is_some_and(|prev| now.saturating_duration_since(prev).as_millis() < 320);
		range_drag.last_bar_click_at = Some(now);
		if is_double_click {
			state.view.playback.reset_playback_range();
			*drag_mode = DragMode::None;
		} else if near_left && (!near_right || (mouse[0] - x_l).abs() <= (mouse[0] - x_h).abs()) {
			*drag_mode = DragMode::RangeLeft;
		} else if near_right {
			*drag_mode = DragMode::RangeRight;
		} else if in_middle {
			*drag_mode = DragMode::RangePan;
			range_drag.pan_anchor_x = mouse[0];
			range_drag.pan_start_lo = pb_lo;
			range_drag.pan_start_hi = pb_hi;
		}
	}

	let mut cursor = None;
	if left_down {
		match *drag_mode {
			DragMode::RangeLeft => {
				let pick =
					anim_lo + (((mouse[0] - usable_x0) / usable_w).clamp(0.0, 1.0) * span).round() as i32;
				state
					.view
					.playback
					.set_playback_start(pick.clamp(anim_lo, pb_hi));
				cursor = Some(UiCursor::ResizeHorizontal);
			}
			DragMode::RangeRight => {
				let pick =
					anim_lo + (((mouse[0] - usable_x0) / usable_w).clamp(0.0, 1.0) * span).round() as i32;
				state
					.view
					.playback
					.set_playback_end(pick.clamp(pb_lo, anim_hi));
				cursor = Some(UiCursor::ResizeHorizontal);
			}
			DragMode::RangePan => {
				let dx_frames = ((mouse[0] - range_drag.pan_anchor_x) / usable_w * span).round() as i32;
				let len = range_drag.pan_start_hi - range_drag.pan_start_lo;
				let mut n_lo = range_drag.pan_start_lo + dx_frames;
				let mut n_hi = range_drag.pan_start_hi + dx_frames;
				if n_lo < anim_lo {
					n_lo = anim_lo;
					n_hi = (anim_lo + len).min(anim_hi);
				}
				if n_hi > anim_hi {
					n_hi = anim_hi;
					n_lo = (anim_hi - len).max(anim_lo);
				}
				state.view.playback.set_playback_range(n_lo, n_hi);
				cursor = Some(UiCursor::ResizeHorizontal);
			}
			_ => {}
		}
	} else if near_left || near_right || in_middle {
		cursor = Some(UiCursor::ResizeHorizontal);
	}

	// Recompute visual handle coordinates after drag update so feedback has zero 1-frame lag.
	let x_lo = frame_to_x(state.view.playback.playback_start());
	let x_hi = frame_to_x(state.view.playback.playback_end());
	let x_l = x_lo.min(x_hi);
	let x_h = x_lo.max(x_hi);

	// Recessed outer track matching empty edit fields (`frame_bg` + 1px `border`).
	frame.filled_rect(bar, white, style.colors.frame_bg);
	frame.rect_stroke(
		bar,
		style.colors.border,
		0.0,
		RoundCorners::NONE,
		1.0,
		white,
	);

	// Active middle playback span bar (exact Viewport button colors).
	let inner_l = x_l + handle_half;
	let inner_r = x_h - handle_half;
	if inner_r > inner_l + 1.0 {
		let mid_rect = Rect::new([inner_l, by0 + 1.0], [inner_r, by1 - 1.0]);
		let mid_col = if *drag_mode == DragMode::RangePan {
			style.colors.button_active
		} else if in_middle {
			style.colors.button_hovered
		} else {
			style.colors.button
		};
		frame.filled_rect(mid_rect, white, mid_col);
		frame.rect_stroke(
			mid_rect,
			style.colors.border,
			0.0,
			RoundCorners::NONE,
			1.0,
			white,
		);
	}

	// Left & Right square `[|]` Maya resize handle buttons (exact Viewport button colors).
	for (hx, dragging, hovered_handle) in [
		(x_l, *drag_mode == DragMode::RangeLeft, near_left),
		(x_h, *drag_mode == DragMode::RangeRight, near_right),
	] {
		let h_rect = Rect::new([hx - handle_half, by0], [hx + handle_half, by1]);
		let h_fill = if dragging {
			style.colors.button_active
		} else if hovered_handle {
			style.colors.button_hovered
		} else {
			style.colors.button
		};
		frame.filled_rect(h_rect, white, h_fill);
		frame.rect_stroke(
			h_rect,
			style.colors.border,
			0.0,
			RoundCorners::NONE,
			1.0,
			white,
		);
		let lx = hx.round();
		frame.line(
			[lx, by0 + 5.0 * scale],
			[lx, by1 - 5.0 * scale],
			style.colors.text,
			(2.0 * scale).round().max(2.0),
			white,
		);
	}

	cursor
}

#[allow(clippy::too_many_arguments)]
fn transport_btn(
	frame: &mut oa::ui::imgui::Frame<'_>,
	id: &str,
	label: &str,
	rect: Rect,
	active: bool,
	colors: [u32; 3],
	active_colors: [u32; 3],
	font: &oa::ui::imgui::Font,
	font_size: f32,
	text_col: u32,
	white: oa::ui::imgui::Texel,
) -> bool {
	let pressed = frame.button(id, rect, white, if active { active_colors } else { colors });
	frame.label(label, font, font_size, rect, [0.5, 0.5], text_col);
	pressed
}
