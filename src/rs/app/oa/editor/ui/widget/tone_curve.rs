//! Interactive neutral-gray response of the viewport's tone-mapped resolve.

use oa::{
	render::{ScenePostConfig, ToneMappingMode},
	ui::imgui::{Font, Frame, MouseButton, Rect, hex_rgba},
	viewer::viewport_mode::{EXPOSURE_EV_MAX, EXPOSURE_EV_MIN},
};

#[cfg(test)]
#[path = "../../../../../../../test/rs/app/oa/editor/ui/widget/test_tone_curve.rs"]
mod tests;

// The plot spans LOG_SPAN stops of scene-linear input, positioned so the
// middle-gray operating point sits LOG_OPERATING_FRACTION across — the domain
// follows the resolved exposure, keeping the response curve visible no
// matter how far auto-exposure has adapted.
const LOG_SPAN: f32 = 10.0;
const LOG_OPERATING_FRACTION: f32 = 0.35;
const MIDDLE_GRAY: f32 = 0.18;
const HIGHLIGHT: f32 = 1.0;

#[derive(Clone, Copy)]
enum Drag {
	Exposure(f32),
	Strength(f32),
}

#[derive(Default)]
pub(in crate::editor) struct ToneCurve {
	drag: Option<Drag>,
}

impl ToneCurve {
	pub(in crate::editor) fn draw(
		&mut self,
		frame: &mut Frame<'_>,
		post: &mut ScenePostConfig,
		resolved_exposure: f32,
		font: &Font,
		font_size: f32,
		scale: f32,
	) {
		let width = frame.content_region_avail()[0];
		if width < 72.0 * scale {
			return;
		}
		let bounds = frame.item_rect([width, 168.0 * scale]);
		let plot = Rect::new(
			[
				bounds.min()[0] + 10.0 * scale,
				bounds.min()[1] + 20.0 * scale,
			],
			[
				bounds.max()[0] - 10.0 * scale,
				bounds.max()[1] - 39.0 * scale,
			],
		);
		// The effective pre-tonemap multiplier: the metered factor while
		// `exposure_auto`, else `2^-EV` of the fixed manual exposure.
		let effective = |post: &ScenePostConfig| {
			if post.exposure_auto {
				resolved_exposure
			} else {
				(-post.exposure).exp2()
			}
		};
		let exposure_scale = effective(post).max(1e-10);
		// Anchor the domain at the scene input that maps to middle gray.
		let log_min = (MIDDLE_GRAY / exposure_scale).log2() - LOG_SPAN * LOG_OPERATING_FRACTION;
		let x = |input: f32| plot.min()[0] + (input.log2() - log_min) / LOG_SPAN * plot.width();
		let y = |output: f32| plot.max()[1] - output * plot.height();
		let points = |post: &ScenePostConfig| {
			let exposure = effective(post);
			[
				[x(MIDDLE_GRAY / exposure), y(response(MIDDLE_GRAY, post))],
				[x(HIGHLIGHT / exposure), y(response(HIGHLIGHT, post))],
			]
		};
		let white = font.white_texel();
		let style = frame.style().colors.clone();
		let [middle, highlight] = points(post);
		let mouse = frame.mouse_pos();
		let hit = |point: [f32; 2]| (mouse[0] - point[0]).hypot(mouse[1] - point[1]) <= 8.0 * scale;
		frame.button("##tone-curve", bounds, white, [0; 3]);
		if frame.is_item_active() && frame.is_mouse_clicked(MouseButton::Left) {
			self.drag = if hit(middle) {
				Some(Drag::Exposure(mouse[0] - middle[0]))
			} else if post.tone_mapping && hit(highlight) {
				Some(Drag::Strength(mouse[1] - highlight[1]))
			} else {
				None
			};
		}
		if frame.is_item_active() && frame.is_mouse_down(MouseButton::Left) {
			match self.drag {
				Some(Drag::Exposure(offset)) if mouse[0] - offset != middle[0] => {
					let log_input = log_min + (mouse[0] - offset - plot.min()[0]) / plot.width() * LOG_SPAN;
					// Dragging the handle pins a fixed EV (metering off).
					post.exposure =
						(-(MIDDLE_GRAY / log_input.exp2()).log2()).clamp(EXPOSURE_EV_MIN, EXPOSURE_EV_MAX);
					post.exposure_auto = false;
				}
				Some(Drag::Strength(offset)) if post.tone_mapping && mouse[1] - offset != highlight[1] => {
					let output = (plot.max()[1] - mouse[1] + offset) / plot.height();
					post.tone_mapping_strength =
						((1.0 - output) / (1.0 - mapped_gray(HIGHLIGHT, post))).clamp(0.0, 1.0);
				}
				_ => {}
			}
		} else {
			self.drag = None;
		}
		// A drag may have flipped `exposure_auto` or retargeted EV/strength:
		// re-anchor the domain so this frame's drawing is self-consistent.
		let exposure_scale = effective(post).max(1e-10);
		let log_min = (MIDDLE_GRAY / exposure_scale).log2() - LOG_SPAN * LOG_OPERATING_FRACTION;
		let x = |input: f32| plot.min()[0] + (input.log2() - log_min) / LOG_SPAN * plot.width();
		let points = |post: &ScenePostConfig| {
			let exposure = effective(post);
			[
				[x(MIDDLE_GRAY / exposure), y(response(MIDDLE_GRAY, post))],
				[x(HIGHLIGHT / exposure), y(response(HIGHLIGHT, post))],
			]
		};

		frame.filled_rect(bounds, white, style.frame_bg);
		for output in [0.0, 0.25, 0.5, 0.75, 1.0] {
			frame.line(
				[plot.min()[0], y(output)],
				[plot.max()[0], y(output)],
				style.separator,
				1.0,
				white,
			);
		}
		let text_size = (font_size - scale).max(8.0);
		for fraction in [0.2, 0.6, 0.95] {
			let input = (log_min + fraction * LOG_SPAN).round().exp2();
			let tick = x(input);
			frame.line(
				[tick, plot.min()[1]],
				[tick, plot.max()[1]],
				style.separator,
				1.0,
				white,
			);
			frame.label(
				&input_label(input),
				font,
				text_size,
				Rect::new(
					[tick - 14.0 * scale, plot.max()[1]],
					[tick + 14.0 * scale, plot.max()[1] + 16.0 * scale],
				),
				[0.5, 0.5],
				style.text_disabled,
			);
		}
		let samples: [[f32; 2]; 97] = std::array::from_fn(|index| {
			let input = (log_min + LOG_SPAN * index as f32 / 96.0).exp2();
			[x(input), y(response(input * exposure_scale, post))]
		});
		frame.polyline(&samples, style.text, false, (1.5 * scale).max(1.0), white);

		let [middle, highlight] = points(post);
		let exposure_color = hex_rgba(0xE2B3_6BFF);
		let strength_color = hex_rgba(0x62B6_FFFF);
		frame.circle_filled(middle, 4.5 * scale, exposure_color, 16, white);
		if post.tone_mapping {
			frame.circle_filled(highlight, 4.5 * scale, strength_color, 16, white);
		}
		frame.label(
			"HDR to linear",
			font,
			text_size,
			Rect::new(
				[plot.min()[0], bounds.min()[1]],
				[plot.max()[0], plot.min()[1]],
			),
			[0.0, 0.5],
			style.text_disabled,
		);
		let legend = Rect::new(
			[plot.min()[0], bounds.max()[1] - 21.0 * scale],
			[plot.max()[0], bounds.max()[1]],
		);
		frame.label_ellipsis(
			"Exposure",
			font,
			text_size,
			Rect::new(legend.min(), [legend.center()[0], legend.max()[1]]),
			[0.0, 0.5],
			exposure_color,
		);
		frame.label_ellipsis(
			"Strength",
			font,
			text_size,
			Rect::new([legend.center()[0], legend.min()[1]], legend.max()),
			[1.0, 0.5],
			if post.tone_mapping {
				strength_color
			} else {
				style.text_disabled
			},
		);
		if self.drag.is_none() {
			if hit(middle) {
				frame.set_item_tooltip("Drag left or right to adjust exposure", font, font_size);
			} else if post.tone_mapping && hit(highlight) {
				frame.set_item_tooltip("Drag up or down to adjust tone strength", font, font_size);
			}
		}
	}
}

// Compact scene-input tick label for power-of-two values at any exposure.
fn input_label(input: f32) -> String {
	if input >= 10_000.0 {
		format!("{:.0}k", input / 1000.0)
	} else if input >= 1.0 {
		format!("{input:.0}")
	} else {
		format!("{input:.2}")
	}
}

// Scalar Hill RRT+ODT fit — the ACES transform's matrices sum to one per row,
// so equal RGB channels stay equal and the gray response is the scalar curve.
fn aces_gray(exposed: f32) -> f32 {
	(exposed * (exposed + 0.0245786) - 0.000090537)
		/ (exposed * (0.983729 * exposed + 0.432951) + 0.238081)
}

// Equal RGB channels stay neutral, so the Khronos PBR Neutral implementation
// in src/slang/graphics/scene/scene_post.frag.slang reduces to its mapped peak.
fn neutral_gray(exposed: f32) -> f32 {
	const COMPRESSION_START: f32 = 0.76;
	let offset = if exposed < 0.08 {
		exposed * (1.0 - 6.25 * exposed)
	} else {
		0.04
	};
	let peak = exposed - offset;
	if peak < COMPRESSION_START {
		peak
	} else {
		let shoulder = 1.0 - COMPRESSION_START;
		1.0 - shoulder * shoulder / (peak + shoulder - COMPRESSION_START)
	}
}

fn mapped_gray(exposed: f32, post: &ScenePostConfig) -> f32 {
	match post.tone_mapping_mode {
		ToneMappingMode::Srgb => exposed.min(1.0),
		ToneMappingMode::Aces => aces_gray(exposed).clamp(0.0, 1.0),
		ToneMappingMode::KhronosNeutral => neutral_gray(exposed),
	}
}

fn response(exposed: f32, post: &ScenePostConfig) -> f32 {
	let clipped = exposed.min(1.0);
	if post.tone_mapping {
		clipped + (mapped_gray(exposed, post) - clipped) * post.tone_mapping_strength
	} else {
		clipped
	}
}
