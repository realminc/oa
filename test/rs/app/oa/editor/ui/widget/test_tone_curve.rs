use super::*;
use oa::{
	Ui,
	ui::imgui::{Context, Display},
};

#[test]
#[ignore = "requires a Vulkan graphics device for ImGui font and compositing"]
fn tone_curve_handles_edit_viewport_settings() -> oa::Result<()> {
	let runtime = oa::Runtime::builder().build()?;
	let mut ui = Ui::init(&runtime, 320, 220)?;
	let mut cache = None;
	let atlas = ui.imgui_font(&mut cache, 13.0)?;
	let mut context = Context::new("tone-curve-test");
	let mut curve = ToneCurve::default();
	let mut post = ScenePostConfig {
		tone_mapping_strength: 0.75,
		..Default::default()
	};
	let display = Display {
		origin: [0.0; 2],
		size: [320.0, 220.0],
		framebuffer_scale: [1.0; 2],
	};
	let mut render = |context: &mut Context, post: &mut ScenePostConfig| -> oa::Result<Vec<u8>> {
		ui.begin_frame(16.0);
		let mut frame = context.frame(display, Rect::new([0.0; 2], display.size));
		frame.set_layout([0.0; 2], [4.0, 3.0]);
		curve.draw(&mut frame, post, 1.0, atlas.font(), 13.0, 1.0);
		ui.draw_imgui(frame, |id| atlas.resolve(id))?;
		ui.end_frame();
		ui.render_rgba8()
	};

	let before = render(&mut context, &mut post)?;
	let middle = before
		.as_chunks::<4>()
		.0
		.iter()
		.position(|p| p == &[226, 179, 107, 255])
		.expect("exposure handle");
	let middle = [(middle % 320) as f32, (middle / 320) as f32 + 3.0];
	context.pointer_position(middle);
	context.mouse_button(MouseButton::Left, true);
	render(&mut context, &mut post)?;
	assert_eq!(post.exposure, 0.0);
	context.pointer_position([middle[0] - 30.0, middle[1]]);
	let after_exposure = render(&mut context, &mut post)?;
	// Dragging left halves the reference input → 2× brighter → EV −1.
	assert!((post.exposure + 1.0).abs() < 0.02);
	assert!(!post.exposure_auto);
	assert_eq!(post.tone_mapping_strength, 0.75);
	assert_ne!(before, after_exposure);
	context.mouse_button(MouseButton::Left, false);
	render(&mut context, &mut post)?;

	let highlight = after_exposure
		.as_chunks::<4>()
		.0
		.iter()
		.position(|p| p == &[98, 182, 255, 255])
		.expect("tone strength handle");
	let highlight = [(highlight % 320) as f32, (highlight / 320) as f32 + 3.0];
	context.pointer_position(highlight);
	context.mouse_button(MouseButton::Left, true);
	render(&mut context, &mut post)?;
	assert_eq!(post.tone_mapping_strength, 0.75);
	context.pointer_position([highlight[0], highlight[1] - 7.0]);
	let after_strength = render(&mut context, &mut post)?;
	// The 7px lift pins the highlight output 7/109 of the 168px plot higher;
	// strength solves (1 - output) / (1 - mapped peak) from the 0.75 baseline.
	let mapped = mapped_gray(HIGHLIGHT, &post);
	let output = 1.0 - (1.0 - mapped) * 0.75 + 7.0 / 109.0;
	let expected = (1.0 - output) / (1.0 - mapped);
	assert!((post.tone_mapping_strength - expected).abs() < 0.02);
	assert!((post.exposure + 1.0).abs() < 0.02);
	assert_ne!(after_exposure, after_strength);
	ui.close()
}
