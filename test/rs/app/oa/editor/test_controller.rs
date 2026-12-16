use super::*;
use oa::{
	Runtime, ViewerConfig, input::CameraNavigationConfig, viewer::viewport_mode as viewport_host,
};
use std::{
	ops::{Deref, DerefMut},
	path::Path,
};
use viewport_host::{DISPLAY_MODES, EXPOSURE_MAX, ModelMode as HostModel};

struct ModelMode<'a> {
	host: HostModel<'a>,
	shared: Rc<RefCell<EditorState>>,
}

impl<'a> ModelMode<'a> {
	fn open(
		runtime: &'a Runtime,
		path: &Path,
		rect: PixelRect,
		navigation: CameraNavigationConfig,
	) -> Result<Self> {
		Self::open_with_tool(runtime, path, rect, navigation, None)
	}
	fn open_with_tool(
		runtime: &'a Runtime,
		path: &Path,
		rect: PixelRect,
		navigation: CameraNavigationConfig,
		make_tool: Option<fn() -> Box<dyn ModelTransformTool>>,
	) -> Result<Self> {
		let slot = RefCell::new(None);
		let create = |view| -> Box<dyn ModelWorkspace> {
			let editor = EditorWorkspace::new(view, crate::editor::default_layout());
			if let Some(make_tool) = make_tool {
				editor.shared.borrow_mut().transform_tool = Some(make_tool());
			}
			slot.replace(Some(editor.shared.clone()));
			Box::new(editor)
		};
		let host = HostModel::open(runtime, path, rect, navigation, Some(&create))?;
		Ok(Self {
			host,
			shared: slot.into_inner().expect("editor factory was called"),
		})
	}
	fn render(
		&mut self,
		ui: &mut Ui<'_>,
		rect: PixelRect,
		_scale: f32,
		config: &ViewerConfig,
	) -> Result<()> {
		self.host.render(ui, rect, config)
	}
	fn display_mode(&self) -> GlbDisplayMode {
		self.shared.borrow().view.display_mode
	}
	fn set_display_mode(&mut self, mode: GlbDisplayMode) {
		self.shared.borrow_mut().view.set_display_mode(mode);
	}
	fn undo_edit(&mut self) -> bool {
		self.shared.borrow_mut().undo_edit()
	}
	fn redo_edit(&mut self) -> bool {
		self.shared.borrow_mut().redo_edit()
	}
	fn route_imgui_text_event(
		&mut self,
		event: &InputEvent,
		mut clipboard: impl FnMut() -> Option<String>,
	) -> bool {
		self
			.shared
			.borrow_mut()
			.route_input(event, false, &mut clipboard)
	}
	fn take_grid_toggle(&mut self) -> bool {
		std::mem::take(&mut self.shared.borrow_mut().view.grid_toggle_pending)
	}
	fn image_extent(&self) -> [u32; 2] {
		let view = self.shared.borrow();
		let image = view.view.image().expect("rendered image");
		[image.width() as u32, image.height() as u32]
	}
}
impl<'a> Deref for ModelMode<'a> {
	type Target = HostModel<'a>;
	fn deref(&self) -> &Self::Target {
		&self.host
	}
}
impl DerefMut for ModelMode<'_> {
	fn deref_mut(&mut self) -> &mut Self::Target {
		&mut self.host
	}
}

fn content_rect(width: u32, height: u32, scale: f32) -> PixelRect {
	let header = ((44.0 * scale).round() as u32).min(height.saturating_sub(1));
	PixelRect::new(
		0,
		header as i32,
		width,
		height.saturating_sub(header).max(1),
	)
}

#[test]
fn edit_journal_merges_undoes_and_redoes() {
	use super::{EditJournal, JournalKind, JournalValue};

	let mut journal = EditJournal::default();
	let rec = |journal: &mut EditJournal, label: &str, merging: bool, before: f32, after: f32| {
		journal.record(
			label,
			merging,
			JournalKind::CameraOptics,
			JournalValue::CameraOptics([before, 36.0, 24.0, 0.1, 10000.0]),
			JournalValue::CameraOptics([after, 36.0, 24.0, 0.1, 10000.0]),
		);
	};

	// A held scrub: repeat edits under the same label+kind coalesce — the
	// top entry's redo snapshot keeps advancing instead of stacking.
	rec(&mut journal, "Exposure", true, 1.0, 2.0);
	rec(&mut journal, "Exposure", true, 2.0, 3.0);
	rec(&mut journal, "Exposure", true, 3.0, 4.0);
	assert_eq!(journal.undo.len(), 1, "held scrub must coalesce");
	match &journal.undo[0].redo {
		JournalValue::CameraOptics([v, ..]) => assert_eq!(*v, 4.0),
		_ => panic!("redo snapshot must be the latest value"),
	}

	// Merge boundary ends the gesture — the next held edit pushes anew.
	journal.end_merge();
	rec(&mut journal, "Exposure", true, 4.0, 5.0);
	assert_eq!(journal.undo.len(), 2, "new gesture must push a new entry");

	// A different label under the pointer doesn't merge into the top.
	rec(&mut journal, "Vignette", true, 0.0, 0.5);
	assert_eq!(journal.undo.len(), 3);

	// Undo/redo stack movement.
	let entry = journal.pop_undo().expect("undo entry");
	journal.push_redo(entry);
	let entry = journal.pop_redo().expect("redo entry");
	journal.push_undo(entry);
	assert_eq!(journal.undo.len(), 3);
	assert_eq!(journal.redo.len(), 0);

	// Recording a fresh edit drops the redo stack.
	let entry = journal.pop_undo().expect("undo entry");
	journal.push_redo(entry);
	assert_eq!(journal.redo.len(), 1);
	rec(&mut journal, "Chroma", false, 0.0, 0.1);
	assert_eq!(journal.redo.len(), 0, "a new edit must clear redo");

	// Depth cap — oldest entries drop past JOURNAL_DEPTH.
	for i in 0..140 {
		rec(&mut journal, &format!("e{i}"), false, 0.0, 1.0);
	}
	assert_eq!(journal.undo.len(), 128);
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn edit_journal_apply_restores_post_transform_visible_and_material() -> oa::Result<()> {
	use super::{JournalKind, JournalValue};
	use oa::{DeviceSelection, Runtime, render::Material, vlm::Vec3};
	use std::path::Path;

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let model = ModelMode::open(
		&runtime,
		Path::new(concat!(
			env!("CARGO_MANIFEST_DIR"),
			"/test/fixtures/render/static-inspection.glb"
		)),
		oa::PixelRect::new(0, 0, 96, 64),
		CameraNavigationConfig::default(),
	)?;
	let mut shared = model.shared.borrow_mut();

	// Post snapshot round trip.
	let before_post = shared.view.post;
	shared.view.post.exposure += 0.25;
	let after_post = shared.view.post;
	shared.record_edit(
		"Exposure",
		false,
		JournalKind::Post,
		JournalValue::Post(before_post),
		JournalValue::Post(after_post),
	);
	assert!(shared.undo_edit());
	assert_eq!(shared.view.post.exposure, before_post.exposure);
	assert!(shared.redo_edit());
	assert_eq!(shared.view.post.exposure, before_post.exposure + 0.25);
	assert!(shared.undo_edit());

	// Transform + visible snapshots on a real scene node.
	let node_index = shared
		.view
		.asset
		.scene()
		.nodes
		.iter()
		.position(|node| node.visible)
		.expect("visible node");
	let node_id = shared.view.asset.scene().nodes[node_index].id;
	let before_transform = shared.view.asset.scene().nodes[node_index].local_transform;
	shared
		.view
		.asset
		.node_mut(node_index)
		.expect("node")
		.local_transform
		.set_position(Vec3 {
			x: 7.0,
			y: 1.0,
			z: -2.0,
		});
	let after_transform = shared.view.asset.scene().nodes[node_index].local_transform;
	shared.record_edit(
		"Translate",
		false,
		JournalKind::Transform(node_id),
		JournalValue::Transform(Box::new(before_transform)),
		JournalValue::Transform(Box::new(after_transform)),
	);
	assert!(shared.undo_edit());
	let restored = shared.view.asset.scene().nodes[node_index]
		.local_transform
		.get_matrix();
	let wanted = before_transform.get_matrix();
	assert!(
		(restored.transform_point(Vec3::default()).x - wanted.transform_point(Vec3::default()).x).abs()
			< 1e-5,
		"undo must restore the transform",
	);

	shared.record_edit(
		"Visible",
		false,
		JournalKind::Visible(node_id),
		JournalValue::Bool(true),
		JournalValue::Bool(false),
	);
	shared.view.asset.set_visible(node_index, false);
	assert!(shared.undo_edit());
	assert!(shared.view.asset.scene().nodes[node_index].visible);

	// Surface material snapshot round trip.
	let material_id = shared
		.view
		.asset
		.scene()
		.materials
		.iter()
		.find(|entry| matches!(entry.data, Material::Surface(_)))
		.map(|entry| entry.id)
		.expect("surface material");
	let before_material = shared
		.view
		.asset
		.material_mut(material_id)
		.expect("material")
		.data
		.clone();
	if let Material::Surface(surface) = &mut shared
		.view
		.asset
		.material_mut(material_id)
		.expect("material")
		.data
	{
		surface.metalness = 0.37;
	}
	let after_material = shared
		.view
		.asset
		.material_mut(material_id)
		.expect("material")
		.data
		.clone();
	shared.record_edit(
		"Metalness",
		false,
		JournalKind::Material(material_id),
		JournalValue::Material(Box::new(before_material.clone())),
		JournalValue::Material(Box::new(after_material)),
	);
	assert!(shared.undo_edit());
	let restored_material = &shared
		.view
		.asset
		.material_mut(material_id)
		.expect("material")
		.data;
	if let (Material::Surface(a), Material::Surface(b)) = (&before_material, restored_material) {
		assert_eq!(a.metalness, b.metalness);
	} else {
		panic!("material kind changed");
	}
	assert!(shared.view.dirty);
	Ok(())
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn imgui_model_button_uses_the_captured_release_and_displays_the_model() -> oa::Result<()> {
	use self::{CameraNavigationConfig, GlbDisplayMode, InputEvent, PixelRect, Ui};
	use oa::{DeviceSelection, Runtime, ViewerConfig};
	use std::path::Path;

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let extent = PixelRect::new(0, 0, 640, 360);
	let mut ui = Ui::init(&runtime, extent.w, extent.h)?;
	let mut model = ModelMode::open(
		&runtime,
		Path::new(concat!(
			env!("CARGO_MANIFEST_DIR"),
			"/test/fixtures/render/static-inspection.glb"
		)),
		extent,
		CameraNavigationConfig::default(),
	)?;
	let config = ViewerConfig::default();
	let draw = |model: &mut ModelMode<'_>, ui: &mut Ui<'_>| -> oa::Result<()> {
		ui.begin_frame(0.0);
		model.render(ui, extent, 1.0, &config)?;
		ui.end_frame();
		Ok(())
	};
	draw(&mut model, &mut ui)?;
	let preview = ui.render_rgba8()?;
	let pixel = |x: usize, y: usize| 4 * (y * extent.w as usize + x);
	let pane = model.shared.borrow().view.viewport_rect;
	ui.begin_frame(0.0);
	model
		.shared
		.borrow()
		.view
		.draw_viewport_canvas(&mut ui, pane)?;
	ui.end_frame();
	let baseline = ui.render_rgba8()?;
	draw(&mut model, &mut ui)?;
	let mode_button = {
		let shared = model.shared.borrow();
		// [C] [G] [W] [S] [T] [R] -> Shaded is slot 3.
		shared.imgui.toolbar.buttons[3].unwrap()
	};
	let x = mode_button.x as f32 + mode_button.w as f32 / 2.0;
	let y = mode_button.y as f32 + mode_button.h as f32 / 2.0;
	let left = mode_button.x as usize;
	let top = mode_button.y as usize;
	assert!((top..top + mode_button.h as usize).any(|row| {
		let start = pixel(left, row);
		let end = start + 4 * mode_button.w as usize;
		baseline[start..end] != preview[start..end]
	}));
	let center = pixel(
		(pane.x + pane.w as i32 / 2) as usize,
		(pane.y + pane.h as i32 / 2) as usize,
	);
	// The textured quad uses the donor's linear sampler. The OA blit
	// uses exact nearest when upscaling, including the first frame after resize.
	assert!(
		baseline[center..][..4]
			.iter()
			.zip(&preview[center..][..4])
			.all(|(&legacy, &indexed)| legacy.abs_diff(indexed) <= 2)
	);

	let down = InputEvent::mouse_down(x, y, 1, 1, 0);
	let up = InputEvent::mouse_up(x, y, 1, 0);
	model.set_display_mode(GlbDisplayMode::Wireframe);
	assert!(model.handle_event(&down, true)?);
	assert!(model.handle_event(&InputEvent::mouse_up(300.0, y, 1, 0), true)?);
	draw(&mut model, &mut ui)?;
	draw(&mut model, &mut ui)?;
	assert_eq!(model.display_mode(), GlbDisplayMode::Wireframe);
	assert!(model.handle_event(&down, true)?);
	assert!(model.handle_event(&up, true)?);
	draw(&mut model, &mut ui)?;
	assert_eq!(model.display_mode(), GlbDisplayMode::Wireframe);
	draw(&mut model, &mut ui)?;
	assert_eq!(model.display_mode(), GlbDisplayMode::Shaded);
	assert!(!model.shared.borrow().view.orbit.is_dragging());

	// The real Editor overlay owns its press and sends a projection request
	// to the library camera. Widen the dock so the cube fits beside the toolbar.
	let extent = PixelRect::new(0, 0, 840, 480);
	ui.resize(extent.w, extent.h)?;
	ui.begin_frame(16.0);
	model.render(&mut ui, extent, 1.0, &config)?;
	ui.end_frame();
	let projection = {
		use crate::editor::ui::widget::navigation_cube::NavigationCubeLayout;

		let shared = model.shared.borrow();
		let toolbar = &shared.imgui.toolbar;
		NavigationCubeLayout::compute(
			shared.view.viewport_rect,
			toolbar.right_x,
			toolbar.bottom_y,
			shared.imgui.last_scale,
		)
		.expect("cube fits the viewport")
		.proj_rect
		.center()
	};
	let [x, y] = projection;
	assert!(model.handle_event(&InputEvent::mouse_down(x, y, 1, 1, 0), true)?);
	assert!(model.handle_event(&InputEvent::mouse_up(x, y, 1, 0), true)?);
	let shared = model.shared.borrow();
	assert_eq!(
		shared.view.orbit.camera.projection(),
		oa::render::CameraProjection::Orthographic
	);
	assert!(shared.selected.nodes().is_empty());
	drop(shared);
	ui.close()?;
	model.close()
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn imgui_viewport_toggles_flip_post_flags() -> oa::Result<()> {
	use self::{CameraNavigationConfig, DISPLAY_MODES, InputEvent, PixelRect, Ui};
	use oa::{DeviceSelection, Runtime, ViewerConfig};
	use std::path::Path;

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let extent = PixelRect::new(0, 0, 960, 320);
	let mut ui = Ui::init(&runtime, extent.w, extent.h)?;
	let mut model = ModelMode::open(
		&runtime,
		Path::new(concat!(
			env!("CARGO_MANIFEST_DIR"),
			"/test/fixtures/render/static-inspection.glb"
		)),
		extent,
		CameraNavigationConfig::default(),
	)?;
	let config = ViewerConfig::default();
	let sample_count = model.shared.borrow().view.post.msaa_samples;
	let draw = |model: &mut ModelMode<'_>, ui: &mut Ui<'_>| -> oa::Result<()> {
		ui.begin_frame(0.0);
		model.render(ui, extent, 1.0, &config)?;
		ui.end_frame();
		Ok(())
	};
	draw(&mut model, &mut ui)?;
	let (buttons, separators, exposure_box, exposure_button, exposure, sp_box, sp_button, sp_field) = {
		let shared = model.shared.borrow();
		let toolbar = &shared.imgui.toolbar;
		(
			toolbar.buttons,
			toolbar.separators,
			toolbar.exposure_box.unwrap(),
			toolbar.exposure_button.unwrap(),
			toolbar.exposure.unwrap(),
			toolbar.sp_box.unwrap(),
			toolbar.sp_button.unwrap(),
			toolbar.sp_field.unwrap(),
		)
	};
	let grid_btn = 1;
	let display_first = 2;
	let all_lights = crate::editor::ui::pane::viewport::LIGHT_FIRST;
	let gi = all_lights + 1;
	let shadows = all_lights + 2;
	let aa = crate::editor::ui::pane::viewport::EFFECT_FIRST;
	let ao = aa + 1;
	let df = ao + 1;
	let sr = df + 1;
	let post_fx = sr + 1;
	let tone_map = post_fx + 1;
	let isolate = crate::editor::ui::pane::viewport::ISOLATE_INDEX;
	let mid = |button: PixelRect| {
		[
			button.x as f32 + button.w as f32 / 2.0,
			button.y as f32 + button.h as f32 / 2.0,
		]
	};
	let center = |index: usize| mid(buttons[index].unwrap());
	let click_at = |model: &mut ModelMode<'_>, ui: &mut Ui<'_>, pos: [f32; 2]| -> oa::Result<()> {
		let [x, y] = pos;
		// The button press activates in the frame after the down event and
		// releases in the frame after the up event.
		assert!(model.handle_event(&InputEvent::mouse_down(x, y, 1, 1, 0), true)?);
		draw(model, ui)?;
		assert!(model.handle_event(&InputEvent::mouse_up(x, y, 1, 0), true)?);
		draw(model, ui)
	};
	let click =
		|model: &mut ModelMode<'_>, ui: &mut Ui<'_>, index: usize| click_at(model, ui, center(index));

	let before = model.shared.borrow().view.post;
	// Layout order: C | G | W S T R | L GI S | AA AO DF SR PF TM | IS | E 1.0 | SP 100%
	assert!(buttons[0].unwrap().x < separators[0].unwrap().x);
	assert!(separators[0].unwrap().x < buttons[grid_btn].unwrap().x);
	assert!(buttons[grid_btn].unwrap().x < separators[1].unwrap().x);
	assert!(buttons[display_first + DISPLAY_MODES.len() - 1].unwrap().x < separators[2].unwrap().x);
	assert!(separators[2].unwrap().x < buttons[all_lights].unwrap().x);
	assert!(buttons[all_lights].unwrap().x < buttons[gi].unwrap().x);
	assert!(buttons[gi].unwrap().x < buttons[shadows].unwrap().x);
	assert!(buttons[shadows].unwrap().x < separators[3].unwrap().x);
	assert!(buttons[ao].unwrap().x < buttons[df].unwrap().x);
	assert!(buttons[df].unwrap().x < buttons[sr].unwrap().x);
	assert!(buttons[sr].unwrap().x < buttons[post_fx].unwrap().x);
	assert!(buttons[post_fx].unwrap().x < buttons[tone_map].unwrap().x);
	assert!(buttons[tone_map].unwrap().x < separators[4].unwrap().x);
	assert!(separators[4].unwrap().x < buttons[isolate].unwrap().x);
	assert!(buttons[isolate].unwrap().x < separators[5].unwrap().x);
	assert!(separators[5].unwrap().x < exposure_box.x);
	assert!(exposure_box.x < exposure.x);
	assert!(exposure_box.y < exposure.y);
	assert!(exposure.x + exposure.w as i32 <= exposure_box.x + exposure_box.w as i32);
	assert!(exposure.y + exposure.h as i32 <= exposure_box.y + exposure_box.h as i32);
	assert!(separators[6].unwrap().x < sp_box.x);
	assert!(sp_box.x <= sp_button.x && sp_button.x < sp_field.x);
	model.shared.borrow_mut().selected = super::ModelSelection::Studio;
	for separator in separators.into_iter().flatten() {
		click_at(&mut model, &mut ui, mid(separator))?;
		assert!(model.shared.borrow().selected == super::ModelSelection::Studio);
		assert_eq!(model.shared.borrow().view.post, before);
	}
	click(&mut model, &mut ui, 0)?;
	assert!(model.shared.borrow().selected == super::ModelSelection::Camera);
	// G button toggles canvas grid.
	let grid_before = model.shared.borrow().view.show_grid;
	click(&mut model, &mut ui, grid_btn)?;
	assert_eq!(model.shared.borrow().view.show_grid, !grid_before);
	assert!(model.take_grid_toggle());
	click(&mut model, &mut ui, grid_btn)?;
	assert_eq!(model.shared.borrow().view.show_grid, grid_before);
	// L (Use All Lights) and S (Shadows) toggles work independently + undo/redo.
	assert_eq!(model.shared.borrow().view.studio.use_all_lights, None);
	click(&mut model, &mut ui, all_lights)?;
	assert_eq!(model.shared.borrow().view.studio.use_all_lights, Some(true));
	assert!(model.undo_edit());
	assert_eq!(model.shared.borrow().view.studio.use_all_lights, None);
	assert!(model.shared.borrow().view.studio.shadows);
	click(&mut model, &mut ui, shadows)?;
	assert!(!model.shared.borrow().view.studio.shadows);
	click(&mut model, &mut ui, shadows)?;
	assert!(model.shared.borrow().view.studio.shadows);
	// GI button toggles world_gi + indirect_lighting together + undo/redo.
	assert!(model.shared.borrow().view.post.world_gi);
	assert!(model.shared.borrow().view.post.indirect_lighting);
	click(&mut model, &mut ui, gi)?;
	assert!(!model.shared.borrow().view.post.world_gi);
	assert!(!model.shared.borrow().view.post.indirect_lighting);
	assert!(model.undo_edit());
	assert!(model.shared.borrow().view.post.world_gi);
	assert!(model.shared.borrow().view.post.indirect_lighting);
	// SR button toggles SSR in Rendered mode + undo/redo.
	let mode_before_sr = model.shared.borrow().view.display_mode;
	model
		.shared
		.borrow_mut()
		.view
		.set_display_mode(GlbDisplayMode::Rendered);
	draw(&mut model, &mut ui)?;
	assert!(model.shared.borrow().view.post.ssr);
	click(&mut model, &mut ui, sr)?;
	assert!(!model.shared.borrow().view.post.ssr);
	assert!(model.undo_edit());
	assert!(model.shared.borrow().view.post.ssr);
	// DF button toggles Depth of Field and records undoable Post history.
	assert!(!model.shared.borrow().view.post.depth_of_field);
	click(&mut model, &mut ui, df)?;
	assert!(model.shared.borrow().view.post.depth_of_field);
	assert!(model.undo_edit());
	assert!(!model.shared.borrow().view.post.depth_of_field);
	model
		.shared
		.borrow_mut()
		.view
		.set_display_mode(mode_before_sr);
	draw(&mut model, &mut ui)?;

	// IS button toggles isolate_selection when a scene node is selected.
	model.shared.borrow_mut().selected = super::ModelSelection::Nodes(vec![0]);
	draw(&mut model, &mut ui)?;
	assert!(!model.shared.borrow().isolate_selection);
	click(&mut model, &mut ui, isolate)?;
	assert!(model.shared.borrow().isolate_selection);
	click(&mut model, &mut ui, isolate)?;
	assert!(!model.shared.borrow().isolate_selection);
	model.shared.borrow_mut().selected = super::ModelSelection::Camera;
	draw(&mut model, &mut ui)?;
	let [ao_x, ao_y] = center(ao);
	let [tone_x, tone_y] = center(tone_map);
	assert!(model.handle_event(&InputEvent::mouse_down(ao_x, ao_y, 1, 1, 0), true)?);
	draw(&mut model, &mut ui)?;
	assert!(model.handle_event(&InputEvent::mouse_up(tone_x, tone_y, 1, 0), true)?);
	draw(&mut model, &mut ui)?;
	assert_eq!(model.shared.borrow().view.post, before);
	assert!(!model.shared.borrow().view.orbit.is_dragging());

	assert_eq!(model.shared.borrow().view.post.msaa_samples, sample_count);
	if sample_count > 1 {
		assert!(
			model
				.shared
				.borrow()
				.view
				.supported_msaa
				.contains(&sample_count)
		);
		click(&mut model, &mut ui, aa)?;
		assert_eq!(model.shared.borrow().view.post.msaa_samples, 1);
		click(&mut model, &mut ui, aa)?;
		assert_eq!(model.shared.borrow().view.post.msaa_samples, sample_count);
	} else {
		click(&mut model, &mut ui, aa)?;
		assert_eq!(model.shared.borrow().view.post.msaa_samples, 1);
	}

	let configured = {
		let mut shared = model.shared.borrow_mut();
		assert!(shared.view.post.ambient_occlusion);
		shared.view.post.ambient_occlusion_strength = 1.75;
		shared.view.post.ambient_occlusion_radius = 2.5;
		shared.view.post.ambient_occlusion_softness = 3.0;
		shared.view.post
	};
	click(&mut model, &mut ui, ao)?;
	{
		let mut shared = model.shared.borrow_mut();
		assert_eq!(
			shared.view.post,
			oa::render::ScenePostConfig {
				ambient_occlusion: false,
				..configured
			}
		);
		assert!(shared.undo_edit());
		assert_eq!(shared.view.post, configured);
		assert!(shared.redo_edit());
		assert!(!shared.view.post.ambient_occlusion);
	}
	click(&mut model, &mut ui, ao)?;
	assert_eq!(model.shared.borrow().view.post, configured);

	assert!(model.shared.borrow().view.post.tone_mapping);
	click(&mut model, &mut ui, tone_map)?;
	assert!(!model.shared.borrow().view.post.tone_mapping);
	assert!(model.shared.borrow().view.post.enabled);
	click(&mut model, &mut ui, post_fx)?;
	assert!(!model.shared.borrow().view.post.enabled);
	assert!(model.shared.borrow().view.post.ambient_occlusion);

	use oa::input::{InputEventKind, Key};
	let type_value = |model: &mut ModelMode<'_>, value: &str| {
		assert!(model.route_imgui_text_event(
			&InputEvent {
				kind: InputEventKind::KeyChar,
				text: String::from(value),
				..Default::default()
			},
			|| None
		));
	};
	let key = |model: &mut ModelMode<'_>, ui: &mut Ui<'_>, key: Key| -> oa::Result<()> {
		for kind in [InputEventKind::KeyDown, InputEventKind::KeyUp] {
			assert!(model.route_imgui_text_event(
				&InputEvent {
					kind,
					key,
					..Default::default()
				},
				|| None
			));
			draw(model, ui)?;
		}
		Ok(())
	};
	let exposure_at = mid(exposure);
	click_at(&mut model, &mut ui, exposure_at)?;
	assert!(ui.text_input_rect().is_some());
	type_value(&mut model, "2.5");
	draw(&mut model, &mut ui)?;
	assert_eq!(model.shared.borrow().view.post.exposure, 1.0);
	key(&mut model, &mut ui, Key::Return)?;
	assert_eq!(model.shared.borrow().view.post.exposure, 2.5);
	assert!(ui.text_input_rect().is_none());
	assert!(model.undo_edit());
	assert_eq!(model.shared.borrow().view.post.exposure, 1.0);
	assert!(model.redo_edit());
	assert_eq!(model.shared.borrow().view.post.exposure, 2.5);

	for (input, finish) in [("3.2", Key::Escape), ("1e99", Key::Return)] {
		click_at(&mut model, &mut ui, exposure_at)?;
		type_value(&mut model, input);
		draw(&mut model, &mut ui)?;
		key(&mut model, &mut ui, finish)?;
		assert_eq!(model.shared.borrow().view.post.exposure, 2.5);
	}
	click_at(&mut model, &mut ui, exposure_at)?;
	type_value(&mut model, "9.0");
	model.handle_event(&InputEvent::mouse_down(20.0, 210.0, 1, 1, 0), true)?;
	model.handle_event(&InputEvent::mouse_up(20.0, 210.0, 1, 0), true)?;
	draw(&mut model, &mut ui)?;
	assert_eq!(model.shared.borrow().view.post.exposure, EXPOSURE_MAX);
	assert!(ui.text_input_rect().is_none());

	// Ctrl+LMB dragging the Exposure field slides exposure live without opening text input,
	// coalescing the whole drag into one undo entry.
	let before_drag = model.shared.borrow().view.post.exposure;
	for (kind, button, x) in [
		(InputEventKind::MouseMove, 0, exposure_at[0]),
		(InputEventKind::MouseDown, 1, exposure_at[0]),
		(InputEventKind::MouseMove, 0, exposure_at[0] - 40.0),
		(InputEventKind::MouseMove, 0, exposure_at[0] - 80.0),
		(InputEventKind::MouseUp, 1, exposure_at[0] - 80.0),
	] {
		let ev = InputEvent {
			kind,
			button,
			mouse_x: x,
			mouse_y: exposure_at[1],
			modifiers: oa::input::INPUT_MOD_CTRL,
			..Default::default()
		};
		model.handle_event(&ev, true)?;
		draw(&mut model, &mut ui)?;
	}
	assert!(ui.text_input_rect().is_none());
	let after_field_drag = model.shared.borrow().view.post.exposure;
	assert!(
		after_field_drag < before_drag - 0.5,
		"Ctrl+LMB drag on Exposure field should decrease exposure (before={before_drag}, after={after_field_drag})"
	);
	assert!(model.undo_edit());
	assert_eq!(model.shared.borrow().view.post.exposure, before_drag);
	assert!(model.redo_edit());
	assert_eq!(model.shared.borrow().view.post.exposure, after_field_drag);

	// Ctrl+LMB dragging starting on the `E` button portion of exposure_box also slides exposure
	// without triggering a reset click.
	let label_x = mid(exposure_button)[0];
	for (kind, button, x) in [
		(InputEventKind::MouseMove, 0, label_x),
		(InputEventKind::MouseDown, 1, label_x),
		(InputEventKind::MouseMove, 0, label_x + 40.0),
		(InputEventKind::MouseUp, 1, label_x + 40.0),
	] {
		let ev = InputEvent {
			kind,
			button,
			mouse_x: x,
			mouse_y: exposure_at[1],
			modifiers: oa::input::INPUT_MOD_CTRL,
			..Default::default()
		};
		model.handle_event(&ev, true)?;
		draw(&mut model, &mut ui)?;
	}
	assert!(ui.text_input_rect().is_none());
	let after_label_drag = model.shared.borrow().view.post.exposure;
	assert!(
		after_label_drag > after_field_drag + 0.2,
		"Ctrl+LMB drag on E button should increase exposure"
	);
	// Plain-clicking the E button resets exposure back to 1.0 (undoable).
	click_at(&mut model, &mut ui, mid(exposure_button))?;
	draw(&mut model, &mut ui)?;
	assert_eq!(model.shared.borrow().view.post.exposure, 1.0);
	assert!(model.undo_edit());
	assert_eq!(model.shared.borrow().view.post.exposure, after_label_drag);
	assert!(model.redo_edit());
	assert_eq!(model.shared.borrow().view.post.exposure, 1.0);

	// SP button cycles 100 -> 75 -> 50 -> 25 -> 100 and resizes the renderer target.
	let full_w = model.image_extent()[0];
	let full_h = model.image_extent()[1];
	assert_eq!(model.shared.borrow().view.screen_percentage, 100);
	for expected in [75_u32, 50, 25, 100] {
		click_at(&mut model, &mut ui, mid(sp_button))?;
		draw(&mut model, &mut ui)?;
		assert_eq!(model.shared.borrow().view.screen_percentage, expected);
		let want_w = ((full_w as f32 * expected as f32 / 100.0).round() as u32).max(1);
		let want_h = ((full_h as f32 * expected as f32 / 100.0).round() as u32).max(1);
		assert_eq!(model.image_extent()[0], want_w);
		assert_eq!(model.image_extent()[1], want_h);
	}
	// Typing a custom percentage into the SP field clamps to 25..=100.
	click_at(&mut model, &mut ui, mid(sp_field))?;
	type_value(&mut model, "60%");
	key(&mut model, &mut ui, Key::Return)?;
	assert_eq!(model.shared.borrow().view.screen_percentage, 60);

	// Ctrl+F toggles the upper-left FPS overlay without reframing.
	assert!(!model.shared.borrow().show_fps);
	let ctrl_f = InputEvent {
		kind: InputEventKind::KeyDown,
		key: Key::F,
		modifiers: oa::input::INPUT_MOD_CTRL,
		..Default::default()
	};
	model.handle_event(&ctrl_f, true)?;
	assert!(model.shared.borrow().show_fps);
	draw(&mut model, &mut ui)?;
	model.handle_event(&ctrl_f, true)?;
	assert!(!model.shared.borrow().show_fps);

	// Hiding every scene node must keep the world-origin grid rendered and locked.
	{
		let mut shared = model.shared.borrow_mut();
		for idx in 0..shared.view.asset.scene().nodes.len() {
			shared.view.asset.set_visible(idx, false);
		}
		shared.view.dirty = true;
	}
	draw(&mut model, &mut ui)?;
	assert!(
		model.shared.borrow().view.frame().is_some(),
		"world-origin grid must remain rendered even when all scene nodes are hidden"
	);

	ui.close()?;
	model.close()
}

#[test]
fn selection_modifiers_and_empty_state_rules() {
	use super::{ModelSelection, SelectionOp};
	use oa::input::{INPUT_MOD_CTRL, INPUT_MOD_NONE, INPUT_MOD_SHIFT};

	assert_eq!(SelectionOp::from_bits(INPUT_MOD_NONE), SelectionOp::Replace);
	assert_eq!(
		SelectionOp::from_bits(INPUT_MOD_CTRL | INPUT_MOD_SHIFT),
		SelectionOp::Add
	);
	assert_eq!(SelectionOp::from_bits(INPUT_MOD_CTRL), SelectionOp::Remove);
	assert_eq!(SelectionOp::from_bits(INPUT_MOD_SHIFT), SelectionOp::Toggle);

	let mut sel = ModelSelection::default();
	assert_eq!(sel, ModelSelection::Empty);

	// Replace with hit selects it; replace with empty clears to Empty.
	sel.apply_nodes(&[1], SelectionOp::Replace);
	assert_eq!(sel, ModelSelection::Nodes(vec![1]));
	sel.apply_nodes(&[], SelectionOp::Replace);
	assert_eq!(sel, ModelSelection::Empty);

	// Ctrl+Shift (Add) adds without duplicating; empty hit is a no-op.
	sel.apply_nodes(&[1], SelectionOp::Add);
	sel.apply_nodes(&[2, 1], SelectionOp::Add);
	assert_eq!(sel, ModelSelection::Nodes(vec![1, 2]));
	sel.apply_nodes(&[], SelectionOp::Add);
	assert_eq!(sel, ModelSelection::Nodes(vec![1, 2]));

	// Shift (Toggle) flips membership: already selected unselects, unselected selects.
	sel.apply_nodes(&[1, 3], SelectionOp::Toggle);
	assert_eq!(sel, ModelSelection::Nodes(vec![2, 3]));
	sel.apply_nodes(&[2, 3], SelectionOp::Toggle);
	assert_eq!(sel, ModelSelection::Empty);

	// Ctrl (Remove) removes matching nodes and collapses to Empty when all removed.
	sel.apply_nodes(&[0, 1, 2], SelectionOp::Replace);
	sel.apply_nodes(&[1], SelectionOp::Remove);
	assert_eq!(sel, ModelSelection::Nodes(vec![0, 2]));
	sel.apply_nodes(&[0, 2], SelectionOp::Remove);
	assert_eq!(sel, ModelSelection::Empty);
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn selection_tool_marquee_empty_click_and_gpu_outlines() -> oa::Result<()> {
	use super::ModelSelection;
	use oa::{
		DeviceSelection, Runtime,
		input::{
			CameraNavigationConfig, INPUT_MOD_CTRL, INPUT_MOD_SHIFT, InputEvent, InputEventKind, Key,
		},
		ui::{PixelRect, Ui},
	};
	use std::path::Path;

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let rect = PixelRect::new(0, 0, 960, 640);
	let mut ui = Ui::init(&runtime, rect.w, rect.h)?;
	let mut model = ModelMode::open(
		&runtime,
		Path::new(concat!(
			env!("CARGO_MANIFEST_DIR"),
			"/test/fixtures/render/static-inspection.glb"
		)),
		rect,
		CameraNavigationConfig::default(),
	)?;
	let config = ViewerConfig::default();

	let render_rgba = |model: &mut ModelMode<'_>, ui: &mut Ui<'_>| -> oa::Result<Vec<u8>> {
		// Ensure any pending async render frame finishes before rendering the updated image.
		for _ in 0..4 {
			if let Some(frame) = model.shared.borrow().view.frame() {
				frame.producer().wait()?;
			}
			ui.begin_frame(16.0);
			model.render(ui, rect, 1.0, &config)?;
			ui.end_frame();
			if !model.shared.borrow().view.dirty {
				break;
			}
		}
		if let Some(frame) = model.shared.borrow().view.frame() {
			frame.producer().wait()?;
		}
		ui.begin_frame(16.0);
		model.render(ui, rect, 1.0, &config)?;
		ui.end_frame();
		ui.render_rgba8()
	};

	// Starts with Empty selection (clean empty Properties) and Orbit tool on OA preset.
	assert_eq!(model.shared.borrow().selected, ModelSelection::Empty);
	assert_eq!(
		model.shared.borrow().active_tool,
		super::ViewportTool::Orbit
	);
	let idle_rgba = render_rgba(&mut model, &mut ui)?;

	// Pressing Q toggles the left-side Select tool on, and clicking the S button toggles it off/on.
	let press_q = InputEvent {
		kind: InputEventKind::KeyDown,
		key: Key::Q,
		..InputEvent::default()
	};
	model.handle_event(&press_q, true)?;
	assert_eq!(
		model.shared.borrow().active_tool,
		super::ViewportTool::Select
	);
	let s_rect = model.shared.borrow().imgui.toolbar.tool_buttons[0]
		.expect("left-side S Select tool button must be laid out");
	assert!(
		s_rect.w >= 30 && s_rect.h >= 30,
		"S button should be larger than top toolbar buttons ({}x{})",
		s_rect.w,
		s_rect.h
	);
	let sx = s_rect.x as f32 + s_rect.w as f32 * 0.5;
	let sy = s_rect.y as f32 + s_rect.h as f32 * 0.5;
	for kind in [
		InputEventKind::MouseMove,
		InputEventKind::MouseDown,
		InputEventKind::MouseUp,
	] {
		let ev = InputEvent {
			kind,
			button: if kind == InputEventKind::MouseMove {
				0
			} else {
				1
			},
			mouse_x: sx,
			mouse_y: sy,
			..InputEvent::default()
		};
		model.handle_event(&ev, true)?;
		render_rgba(&mut model, &mut ui)?;
	}
	assert_eq!(
		model.shared.borrow().active_tool,
		super::ViewportTool::Orbit,
		"clicking S button must toggle Select tool off"
	);
	// Turn Select tool back on via Q.
	model.handle_event(&press_q, true)?;
	assert_eq!(
		model.shared.borrow().active_tool,
		super::ViewportTool::Select
	);

	// Marquee rectangle drag across the entire 3D viewport selects all visible mesh nodes.
	let vp = model.shared.borrow().view.viewport_rect;
	let x0 = vp.x as f32 + 60.0;
	let y0 = vp.y as f32 + 80.0;
	let x1 = (vp.x + vp.w as i32) as f32 - 60.0;
	let y1 = (vp.y + vp.h as i32) as f32 - 40.0;
	model.handle_event(&InputEvent::mouse_down(x0, y0, 1, 1, 0), true)?;
	model.handle_event(&InputEvent::mouse_move(x1, y1, 0), true)?;
	assert!(
		model
			.shared
			.borrow()
			.marquee
			.and_then(super::MarqueeDrag::rect)
			.is_some(),
		"dragging with Select tool active must build a marquee rect"
	);
	let _marquee_rgba = render_rgba(&mut model, &mut ui)?;
	model.handle_event(&InputEvent::mouse_up(x1, y1, 1, 0), true)?;
	let selected_nodes = model.shared.borrow().selected.nodes().to_vec();
	assert!(
		!selected_nodes.is_empty(),
		"marquee drag across the model must select at least one mesh node"
	);
	let selected_rgba = render_rgba(&mut model, &mut ui)?;
	let vp_diff_selected = count_viewport_pixel_diffs(&idle_rgba, &selected_rgba, rect.w, vp);
	assert!(
		vp_diff_selected > 40,
		"selected object(s) must render a visible GPU selection outline (diff={vp_diff_selected}px)"
	);

	// Verify multi-select common tabs: a node without material + a mesh node exposes Transform only.
	{
		let shared = model.shared.borrow();
		let mesh_idx = selected_nodes[0];
		assert_eq!(
			crate::editor::ui::pane::properties::common_node_tabs(&shared, &[mesh_idx]),
			(
				true,
				shared.view.asset.scene().nodes[mesh_idx].material.is_some()
			)
		);
		if let Some(group_idx) = shared
			.view
			.asset
			.scene()
			.nodes
			.iter()
			.position(|n| n.material.is_none())
		{
			assert_eq!(
				crate::editor::ui::pane::properties::common_node_tabs(&shared, &[group_idx, mesh_idx]),
				(true, false),
				"mixed group + mesh selection must show only common Transform tab (no Material tab)"
			);
		}
	}

	// Ctrl+click removes the node; Shift+click toggles; Ctrl+Shift adds.
	let first = selected_nodes[0];
	model
		.shared
		.borrow_mut()
		.selected
		.apply_nodes(&[first], super::SelectionOp::from_bits(INPUT_MOD_CTRL));
	assert!(!model.shared.borrow().selected.contains_node(first));
	model.shared.borrow_mut().selected.apply_nodes(
		&[first],
		super::SelectionOp::from_bits(INPUT_MOD_CTRL | INPUT_MOD_SHIFT),
	);
	assert!(model.shared.borrow().selected.contains_node(first));
	model
		.shared
		.borrow_mut()
		.selected
		.apply_nodes(&[first], super::SelectionOp::from_bits(INPUT_MOD_SHIFT));
	assert!(!model.shared.borrow().selected.contains_node(first));

	// Clicking empty space in the viewport clears selection to Empty (not Camera).
	let empty_x = (vp.x + vp.w as i32) as f32 - 14.0;
	let empty_y = (vp.y + vp.h as i32) as f32 - 14.0;
	model.handle_event(&InputEvent::mouse_down(empty_x, empty_y, 1, 1, 0), true)?;
	model.handle_event(&InputEvent::mouse_up(empty_x, empty_y, 1, 0), true)?;
	assert_eq!(
		model.shared.borrow().selected,
		ModelSelection::Empty,
		"clicking empty viewport space must clear selection to Empty"
	);

	// Pre-highlight (hover) over a mesh node produces a distinct GPU outline/tint frame.
	{
		let mut shared = model.shared.borrow_mut();
		shared.hovered_node = Some(first);
		shared.view.dirty = true;
	}
	let hovered_rgba = render_rgba(&mut model, &mut ui)?;
	let vp_diff_hovered = count_viewport_pixel_diffs(&idle_rgba, &hovered_rgba, rect.w, vp);
	assert!(
		vp_diff_hovered > 40,
		"hovered object must render a visible GPU pre-highlight (diff={vp_diff_hovered}px)"
	);

	model.close()?;
	ui.close()
}

fn count_viewport_pixel_diffs(a: &[u8], b: &[u8], stride_w: u32, vp: oa::ui::PixelRect) -> usize {
	let mut diffs = 0usize;
	// Skip top toolbar band (y < 40) so only 3D viewport pixels are compared.
	let y_start = (vp.y + 44).max(0) as usize;
	let y_end = (vp.y + vp.h as i32).max(0) as usize;
	let x_start = (vp.x + 48).max(0) as usize;
	let x_end = (vp.x + vp.w as i32 - 140).max(x_start as i32) as usize;
	for y in y_start..y_end {
		for x in x_start..x_end {
			let off = (y * stride_w as usize + x) * 4;
			let dr = a[off].abs_diff(b[off]);
			let dg = a[off + 1].abs_diff(b[off + 1]);
			let db = a[off + 2].abs_diff(b[off + 2]);
			if dr.max(dg).max(db) >= 12 {
				diffs += 1;
			}
		}
	}
	diffs
}

#[test]
#[ignore = "requires a Vulkan graphics device"]
fn model_tool_updates_render_and_participates_in_undo_and_redo() -> oa::Result<()> {
	use super::{ModelSelection, ModelToolView, ModelTransformTool, ViewportTool};
	use crate::editor::tool::ModelToolEdit;
	use oa::{
		DeviceSelection, Runtime, Transform,
		input::{CameraNavigationConfig, InputEvent, InputEventKind, Key},
		render::{Scene, SceneNodeId},
		ui::imgui::{Font, Frame},
		ui::{PixelRect, Ui},
		vlm::Vec3,
	};
	use std::path::Path;

	#[derive(Default)]
	struct TestTool {
		start: Option<(SceneNodeId, Transform)>,
	}

	impl ModelTransformTool for TestTool {
		fn is_dragging(&self) -> bool {
			self.start.is_some()
		}

		fn cancel(&mut self) {
			self.start = None;
		}

		fn hover(&mut self, _: ModelToolView<'_>, _: Option<[f32; 2]>) -> bool {
			false
		}

		fn begin_drag(&mut self, view: ModelToolView<'_>, _: [f32; 2], _: bool) -> bool {
			assert_eq!(view.mode, ViewportTool::Translate);
			let node = &view.scene.nodes[view.selected[0]];
			self.start = Some((node.id, node.local_transform));
			true
		}

		fn update_drag(&mut self, _: ModelToolView<'_>, _: [f32; 2]) -> Vec<(SceneNodeId, Transform)> {
			let (id, mut transform) = self.start.unwrap();
			transform.set_position(
				transform.position()
					+ Vec3 {
						x: 0.6,
						y: 0.0,
						z: 0.0,
					},
			);
			vec![(id, transform)]
		}

		fn end_drag(&mut self, scene: &Scene) -> Option<ModelToolEdit> {
			let (id, before) = self.start.take()?;
			let after = scene
				.nodes
				.iter()
				.find(|node| node.id == id)?
				.local_transform;
			Some(ModelToolEdit {
				label: "Test Translate",
				changes: vec![(id, before, after)],
			})
		}

		fn draw(&mut self, _: ModelToolView<'_>, _: &mut Frame<'_>, _: &Font, _: f32) {}
	}

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let rect = PixelRect::new(0, 0, 960, 640);
	let mut ui = Ui::init(&runtime, rect.w, rect.h)?;
	let mut model = ModelMode::open_with_tool(
		&runtime,
		Path::new(concat!(
			env!("CARGO_MANIFEST_DIR"),
			"/test/fixtures/render/static-inspection.glb"
		)),
		rect,
		CameraNavigationConfig::default(),
		Some(|| Box::<TestTool>::default()),
	)?;
	let config = ViewerConfig::default();

	let render_rgba = |model: &mut ModelMode<'_>, ui: &mut Ui<'_>| -> oa::Result<Vec<u8>> {
		for _ in 0..4 {
			if let Some(frame) = model.shared.borrow().view.frame() {
				frame.producer().wait()?;
			}
			ui.begin_frame(16.0);
			model.render(ui, rect, 1.0, &config)?;
			ui.end_frame();
			if !model.shared.borrow().view.dirty {
				break;
			}
		}
		if let Some(frame) = model.shared.borrow().view.frame() {
			frame.producer().wait()?;
		}
		ui.begin_frame(16.0);
		model.render(ui, rect, 1.0, &config)?;
		ui.end_frame();
		ui.render_rgba8()
	};

	let _ = render_rgba(&mut model, &mut ui)?;
	// All 4 left-side tool buttons (Select/Translate/Rotate/Scale) are laid out pixel-aligned
	// to C + first separator.
	{
		let shared = model.shared.borrow();
		let sep0 = shared.imgui.toolbar.separators[0].expect("first separator");
		let btn0 = shared.imgui.toolbar.buttons[0].expect("C button");
		let expected_w = (sep0.x + sep0.w as i32 - btn0.x) as u32;
		for (i, slot) in shared.imgui.toolbar.tool_buttons.iter().enumerate() {
			let r = slot.unwrap_or_else(|| panic!("tool button {i} missing"));
			assert_eq!(r.x, btn0.x);
			assert_eq!(r.w, expected_w);
			assert_eq!(r.h, expected_w);
		}
	}

	// Pick the first mesh node.
	let mesh_idx = model
		.shared
		.borrow()
		.view
		.asset
		.scene()
		.nodes
		.iter()
		.position(|n| n.mesh.0 != 0)
		.expect("asset needs a mesh node");
	{
		let mut shared = model.shared.borrow_mut();
		shared.selected = ModelSelection::Nodes(vec![mesh_idx]);
		shared.view.dirty = true;
	}
	let vp = model.shared.borrow().view.viewport_rect;
	let before_rgba = render_rgba(&mut model, &mut ui)?;

	// 1. Live Properties transform refresh: mutating `node_mut` immediately refreshes viewport
	// pixels without hiding/unhiding anything.
	let orig_pos = model.shared.borrow().view.asset.scene().nodes[mesh_idx]
		.local_transform
		.position();
	{
		let mut shared = model.shared.borrow_mut();
		shared
			.view
			.asset
			.node_mut(mesh_idx)
			.unwrap()
			.local_transform
			.set_position(
				orig_pos
					+ Vec3 {
						x: 0.6,
						y: 0.0,
						z: 0.0,
					},
			);
		shared.view.dirty = true;
	}
	let moved_rgba = render_rgba(&mut model, &mut ui)?;
	assert!(
		count_viewport_pixel_diffs(&before_rgba, &moved_rgba, rect.w, vp) > 100,
		"modifying node transform via node_mut must refresh the 3D viewport live"
	);
	// Restore before testing gizmos.
	{
		let mut shared = model.shared.borrow_mut();
		shared
			.view
			.asset
			.node_mut(mesh_idx)
			.unwrap()
			.local_transform
			.set_position(orig_pos);
		shared.refresh_row_bounds();
		shared.view.dirty = true;
	}
	let _ = render_rgba(&mut model, &mut ui)?;

	// Exercise editor tool dispatch and the host journal here; the concrete handles
	// and drag math are tested in the binary.
	model.handle_event(
		&InputEvent {
			kind: InputEventKind::KeyDown,
			key: Key::W,
			..Default::default()
		},
		true,
	)?;
	let [x, y] = [
		vp.x as f32 + vp.w as f32 / 2.0,
		vp.y as f32 + vp.h as f32 / 2.0,
	];
	model.handle_event(&InputEvent::mouse_down(x, y, 1, 1, 0), true)?;
	model.handle_event(&InputEvent::mouse_move(x + 30.0, y, 0), true)?;
	let dragged = render_rgba(&mut model, &mut ui)?;
	model.handle_event(&InputEvent::mouse_up(x + 30.0, y, 1, 0), true)?;
	let position = |model: &ModelMode<'_>| {
		model.shared.borrow().view.asset.scene().nodes[mesh_idx]
			.local_transform
			.position()
	};
	assert!((position(&model) - orig_pos).length() > 0.5);
	assert!(count_viewport_pixel_diffs(&dragged, &before_rgba, rect.w, vp) > 100);
	let shortcut = |modifiers| InputEvent {
		kind: InputEventKind::KeyDown,
		key: Key::Z,
		modifiers,
		..Default::default()
	};
	let undo = shortcut(INPUT_MOD_CTRL);
	assert!(
		!model
			.shared
			.borrow_mut()
			.route_input(&undo, true, &mut || None)
	);
	assert!(model.route_imgui_text_event(&undo, || None));
	assert_eq!(position(&model), orig_pos);
	assert!(model.route_imgui_text_event(&shortcut(INPUT_MOD_CTRL | INPUT_MOD_SHIFT), || None));
	assert!((position(&model) - orig_pos).length() > 0.5);

	model.close()?;
	ui.close()
}

#[test]
fn transform_pivot_rotates_around_object_center_without_changing_translation() {
	use oa::Transform;
	use oa::vlm::{Quat, Vec3};

	// Simulate an offset glTF mesh whose vertices sit around (0, 2, 0) while its
	// initial local_transform is identity (translation = 0,0,0).
	let center = Vec3 {
		x: 0.0,
		y: 2.0,
		z: 0.0,
	};
	let top_vertex = Vec3 {
		x: 0.0,
		y: 3.0,
		z: 0.0,
	};
	let mut tr = Transform::default();
	tr.set_pivot_preserving_matrix(center);
	assert_eq!(tr.position(), Vec3::default());
	assert_eq!(tr.pivot(), center);
	assert!((tr.get_matrix().transform_point(center) - center).length() < 1e-6);

	// Rotating 90° around +Z must spin `top_vertex` around `center` to (-1, 2, 0),
	// keep `center` fixed at (0, 2, 0), and leave `tr.position()` strictly (0, 0, 0).
	let rot_z90 = Quat::try_from_axis_angle(
		Vec3 {
			x: 0.0,
			y: 0.0,
			z: 1.0,
		},
		std::f32::consts::FRAC_PI_2,
	)
	.unwrap();
	tr.set_rotation(rot_z90);
	assert_eq!(
		tr.position(),
		Vec3::default(),
		"rotating around object-center pivot must keep translation at (0, 0, 0)"
	);
	let m = tr.get_matrix();
	let center_after = m.transform_point(center);
	assert!(
		(center_after - center).length() < 1e-5,
		"object center must remain fixed during rotation (got {center_after:?})"
	);
	let top_after = m.transform_point(top_vertex);
	let expected_top = Vec3 {
		x: -1.0,
		y: 2.0,
		z: 0.0,
	};
	assert!(
		(top_after - expected_top).length() < 1e-5,
		"vertex must orbit around object center, not world zero (got {top_after:?}, expected {expected_top:?})"
	);

	// Round-trip `set_matrix(tr.get_matrix())` must preserve translation and rotation.
	let mut roundtrip = Transform::default();
	roundtrip.set_pivot(center);
	roundtrip.set_matrix(m).expect("round-trip set_matrix");
	assert!((roundtrip.position() - Vec3::default()).length() < 1e-5);
	assert!(roundtrip.rotation().dot(rot_z90).abs() > 0.9999);
}

#[test]
fn property_clipboard_format_and_parse_round_trip() {
	use crate::editor::ui::pane::properties::{
		format_scalar, format_vec, parse_color3, parse_scalar, parse_vec,
	};

	assert_eq!(format_scalar(1.5), "1.500000");
	assert_eq!(parse_scalar("  -2.25 \n"), Some(-2.25));
	assert_eq!(parse_scalar("nan"), None);
	assert_eq!(parse_scalar("inf"), None);

	let v = [1.0, -2.5, 3.25];
	let encoded = format_vec(&v);
	assert_eq!(parse_vec(&encoded, 3), Some(v.to_vec()));
	assert_eq!(parse_vec("1 2 3", 3), Some(vec![1.0, 2.0, 3.0]));
	assert_eq!(parse_vec("1, 2", 3), None);

	let hex = parse_color3("#FF8000").expect("hex color");
	assert!((hex[0] - 1.0).abs() < 1e-3);
	assert!((hex[1] - 128.0 / 255.0).abs() < 1e-3);
	assert!(hex[2].abs() < 1e-3);
	assert_eq!(parse_color3("0.2, 1.5, -0.3"), Some([0.2, 1.0, 0.0]));
}

#[test]
#[ignore = "requires a Vulkan raster device"]
fn imgui_workspace_renders_dark_modern_tabs_and_inspector_at_multiple_dpi_scales() -> oa::Result<()>
{
	use super::ModelSelection;

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| oa::DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
		.join("test/fixtures/render/static-inspection.glb");
	let config = ViewerConfig::default();

	for (lane, logical_width) in [("narrow", 820.0), ("wide", 1280.0)] {
		for scale in [1.0_f32, 1.5, 2.0] {
			let width = (logical_width * scale).round() as u32;
			let height = (640.0 * scale).round() as u32;
			let viewport = content_rect(width, height, scale);
			let mut model = ModelMode::open(&runtime, &path, viewport, Default::default())?;
			let mut ui = Ui::init_with_style(&runtime, width, height, config.style.clone())?;
			ui.set_content_scale(scale)?;
			let draw = |ui: &mut Ui<'_>, model: &mut ModelMode<'_>| -> oa::Result<Vec<u8>> {
				ui.begin_frame(16.0);
				model.render(ui, viewport, scale, &config)?;
				ui.end_frame();
				ui.render_rgba8()
			};
			let empty_inspector = draw(&mut ui, &mut model)?;
			let splitter = (4.0 * scale).round();
			let dock_x = ((width as f32 - splitter) * 0.76).round() + splitter;
			{
				let mut shared = model.shared.borrow_mut();
				let first_mesh = shared
					.view
					.asset
					.scene()
					.nodes
					.iter()
					.position(|node| node.mesh.0 != 0)
					.expect("inspection fixture has a mesh node");
				shared.selected = ModelSelection::Nodes(vec![first_mesh]);
				shared.view.dirty = true;
			}
			let rgba = draw(&mut ui, &mut model)?;
			let stride = width as usize * 4;
			let changed_inspector = rgba
				.chunks_exact(stride)
				.zip(empty_inspector.chunks_exact(stride))
				.skip((370.0 * scale) as usize)
				.any(|(after, before)| after[dock_x as usize * 4..] != before[dock_x as usize * 4..]);
			assert!(
				changed_inspector,
				"inspector stayed empty at {lane} scale {scale}"
			);
			// Verify the Dark Modern #0078D4 blue active-tab overline is present in
			// the top tab-strip band of the workspace at every DPI scale.
			let top_y = viewport.y as usize;
			let overline_rows = (top_y..(top_y + (6.0 * scale).ceil() as usize).min(height as usize))
				.any(|y| {
					rgba[y * stride..(y + 1) * stride]
						.as_chunks::<4>()
						.0
						.iter()
						.any(|p| p[2] > 180 && p[1] > 90 && p[0] < 40)
				});
			assert!(
				overline_rows,
				"Dark Modern blue active-tab overline missing at scale {scale}"
			);
			if let Some(dir) = std::env::var_os("OA_TEST_IMGUI_CAPTURE_DIR") {
				let name = format!("oa-workspace-{lane}-{}.png", (scale * 100.0) as u32);
				let output = std::path::PathBuf::from(dir).join(name);
				oa::image::save_rgba_file(&rgba, width, height, output, 95)?;
			}
			ui.close()?;
			model.close()?;
		}
	}
	Ok(())
}
#[test]
#[ignore = "requires Vulkan raster and UI composition"]
fn glb_material_fields_use_editor_palette_and_accept_pointer_input() -> Result<()> {
	use oa::input::InputEvent;
	use std::path::PathBuf;

	const WIDTH: u32 = 1280;
	const HEIGHT: u32 = 720;
	let runtime = Runtime::builder()
		.devices(oa::DeviceSelection::Index(0))
		.build()?;
	let path = std::env::var_os("OA_TEST_GLB_PATH").map_or_else(
		|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("test/fixtures/render/static-inspection.glb"),
		PathBuf::from,
	);
	let host = oa::render::load_glb(&path)?;
	let scene = host.scene();
	let rows = scene_rows(scene);
	let ordinal = outliner_rows(&rows)
		.into_iter()
		.position(|index| scene.nodes[index].material.is_some())
		.expect("asset needs a material-bearing node");
	let viewport = content_rect(WIDTH, HEIGHT, 1.0);
	let mut model = ModelMode::open(&runtime, &path, viewport, Default::default())?;
	let config = ViewerConfig::default();
	let mut ui = Ui::init_with_style(&runtime, WIDTH, HEIGHT, config.style.clone())?;
	let draw = |ui: &mut Ui<'_>, model: &mut ModelMode<'_>| -> Result<Vec<u8>> {
		ui.begin_frame(16.0);
		model.render(ui, viewport, 1.0, &config)?;
		ui.end_frame();
		ui.render_rgba8()
	};
	let click = |ui: &mut Ui<'_>, model: &mut ModelMode<'_>, x: f32, y: f32| -> Result<()> {
		for kind in [
			InputEventKind::MouseMove,
			InputEventKind::MouseDown,
			InputEventKind::MouseUp,
		] {
			let event = InputEvent {
				kind,
				button: if kind == InputEventKind::MouseMove {
					0
				} else {
					1
				},
				mouse_x: x,
				mouse_y: y,
				..Default::default()
			};
			ui.route_event(&event);
			model.handle_event(&event, true)?;
			draw(ui, model)?;
		}
		Ok(())
	};
	draw(&mut ui, &mut model)?;
	let dock_x = ((WIDTH - 4) as f32 * 0.76).round() as usize + 4;
	let properties_y =
		viewport.y as usize + ((viewport.h - 4) as f32 * 0.48).round() as usize + 4 + 28;
	// Native ImGui Outliner: 28px tab bar + 4px pad + 24px filter + 4px gap + 24px header + 25px rows.
	let node_y =
		viewport.y as usize + 28 + 4 + 24 + 4 + 24 + (ordinal + VIEWPORT_ROWS.len()) * 25 + 12;
	click(&mut ui, &mut model, (dock_x + 118) as f32, node_y as f32)?;
	// Hover and scroll Properties down so Material -> Base sliders (Metalness / Roughness) are visible.
	let props_hover = InputEvent {
		kind: InputEventKind::MouseMove,
		mouse_x: (dock_x + 118) as f32,
		mouse_y: (properties_y + 80) as f32,
		..Default::default()
	};
	ui.route_event(&props_hover);
	model.handle_event(&props_hover, true)?;
	draw(&mut ui, &mut model)?;
	let scroll_props = InputEvent {
		kind: InputEventKind::MouseScroll,
		mouse_x: (dock_x + 118) as f32,
		mouse_y: (properties_y + 80) as f32,
		scroll_y: -2.5,
		..Default::default()
	};
	ui.route_event(&scroll_props);
	model.handle_event(&scroll_props, true)?;
	let selected = draw(&mut ui, &mut model)?;
	let width = WIDTH as usize;
	// Locate a Material -> Base scalar input field in the lower half of the Properties pane
	// (value column starts around dock_x + 125..dock_x + 210) and verify:
	// 1) No blue slider grab bars are drawn inside that field when idle.
	// 2) Ctrl + LMB horizontal drag scrubs the value smoothly like Maya.
	// 3) Plain LMB click enters text input and typing commits a numeric edit.
	let is_blue_grab =
		|pixel: &[u8; 4]| pixel[0] < 35 && (100..=155).contains(&pixel[1]) && pixel[2] >= 185;
	let mat_id = scene.nodes[outliner_rows(&rows)[ordinal]]
		.material
		.expect("selected node material");
	let field_x = (dock_x + 160) as f32;
	let mut target_y = None;
	let snapshot_surface = |model: &ModelMode<'_>| -> oa::render::SurfaceMaterial {
		model
			.shared
			.borrow()
			.view
			.asset
			.scene()
			.materials
			.iter()
			.find(|m| m.id == mat_id)
			.and_then(|m| match &m.data {
				oa::render::Material::Surface(s) => Some(s.clone()),
				_ => None,
			})
			.expect("surface material")
	};
	let initial_surface = snapshot_surface(&model);
	for y in ((properties_y + 120)..(HEIGHT as usize - 20)).step_by(12) {
		let before = snapshot_surface(&model);
		let mut send_ctrl_drag = |dx: f32| -> Result<()> {
			for (kind, button, x) in [
				(InputEventKind::MouseMove, 0, field_x),
				(InputEventKind::MouseDown, 1, field_x),
				(InputEventKind::MouseMove, 0, field_x + dx),
				(InputEventKind::MouseUp, 1, field_x + dx),
			] {
				let event = InputEvent {
					kind,
					button,
					mouse_x: x,
					mouse_y: y as f32,
					modifiers: oa::input::INPUT_MOD_CTRL,
					..Default::default()
				};
				ui.route_event(&event);
				model.handle_event(&event, true)?;
				draw(&mut ui, &mut model)?;
			}
			Ok(())
		};
		send_ctrl_drag(50.0)?;
		if snapshot_surface(&model) != before {
			target_y = Some(y);
			break;
		}
	}
	let field_y = target_y.expect("Ctrl+LMB dragging a Material scalar input field should edit it");
	let band_lo = field_y.saturating_sub(8).max(properties_y);
	let band_hi = (field_y + 9).min(HEIGHT as usize);
	// The idle scalar field row itself must render as a flat input field (no blue slider grab).
	let idle_has_blue_grab = (band_lo..band_hi).any(|y| {
		selected[(y * width + dock_x + 110) * 4..((y + 1) * width) * 4]
			.as_chunks::<4>()
			.0
			.iter()
			.any(is_blue_grab)
	});
	assert!(
		!idle_has_blue_grab,
		"idle Material scalar input field must not draw a blue slider grab"
	);
	let after_drag = draw(&mut ui, &mut model)?;
	assert!(
		(band_lo..band_hi).any(|y| {
			let row = (y * width + dock_x) * 4..((y + 1) * width) * 4;
			selected[row.clone()] != after_drag[row]
		}),
		"Ctrl+LMB sliding the field should update the value readout"
	);
	let after_drag_surface = snapshot_surface(&model);
	assert_ne!(after_drag_surface, initial_surface);
	// Now plain LMB click the same field (no Ctrl), type "0.333", and press Enter.
	click(&mut ui, &mut model, field_x, field_y as f32)?;
	let mut no_clip = || None;
	for ch in ['0', '.', '3', '3', '3'] {
		let ev = InputEvent {
			kind: InputEventKind::KeyChar,
			text: ch.to_string(),
			..Default::default()
		};
		assert!(
			model
				.shared
				.borrow_mut()
				.route_input(&ev, true, &mut no_clip)
		);
		draw(&mut ui, &mut model)?;
	}
	let enter = InputEvent {
		kind: InputEventKind::KeyDown,
		key: oa::input::Key::Return,
		..Default::default()
	};
	assert!(
		model
			.shared
			.borrow_mut()
			.route_input(&enter, true, &mut no_clip)
	);
	draw(&mut ui, &mut model)?;
	let after_type_surface = snapshot_surface(&model);
	assert_ne!(
		after_type_surface, after_drag_surface,
		"plain LMB click + typing into the field should commit the typed value"
	);
	if let Some(path) = std::env::var_os("OA_TEST_VIEWER_SCREENSHOT") {
		oa::image::save_rgba_file(&selected, WIDTH, HEIGHT, PathBuf::from(path), 95)?;
	}
	ui.close()?;
	model.close()?;
	Ok(())
}

#[test]
#[ignore = "requires a Vulkan raster device and OpenImageIO for the supplied EXR"]
fn glb_dome_path_changes_rendered_lighting() -> Result<()> {
	use std::path::PathBuf;

	let Some(exr) = std::env::var_os("OA_TEST_ENVIRONMENT_EXR") else {
		return Ok(());
	};
	let runtime = Runtime::builder()
		.devices(oa::DeviceSelection::Index(0))
		.build()?;
	let path = std::env::var_os("OA_TEST_GLB_PATH").map_or_else(
		|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("test/fixtures/render/static-inspection.glb"),
		PathBuf::from,
	);
	const WIDTH: u32 = 800;
	const HEIGHT: u32 = 580;
	let viewport = content_rect(WIDTH, HEIGHT, 1.0);
	let mut model = ModelMode::open(&runtime, &path, viewport, Default::default())?;
	model.set_display_mode(oa::render::GlbDisplayMode::Rendered);
	let config = ViewerConfig::default();
	let mut ui = Ui::init_with_style(&runtime, WIDTH, HEIGHT, config.style.clone())?;
	let draw = |ui: &mut Ui<'_>, model: &mut ModelMode<'_>| -> Result<Vec<u8>> {
		ui.begin_frame(16.0);
		model.render(ui, viewport, 1.0, &config)?;
		ui.end_frame();
		ui.render_rgba8()
	};
	draw(&mut ui, &mut model)?;
	let procedural = draw(&mut ui, &mut model)?;
	let dock_x = ((WIDTH - 4) as f32 * 0.76).round() + 4.0;
	{
		let mut shared = model.shared.borrow_mut();
		shared.environment_path = exr.to_string_lossy().into_owned();
		shared
			.view
			.studio
			.set_environment_file(&runtime, Some(Path::new(&exr)))?;
		assert!(shared.view.studio.has_environment());
		shared.view.dirty = true;
	}
	draw(&mut ui, &mut model)?;
	let textured = draw(&mut ui, &mut model)?;
	let left = |pixels: &[u8]| {
		pixels
			.as_chunks::<{ WIDTH as usize * 4 }>()
			.0
			.iter()
			.flat_map(|row| row[..((dock_x as usize - 8) * 4)].iter().copied())
			.collect::<Vec<_>>()
	};
	assert!(
		left(&procedural)
			.iter()
			.zip(left(&textured))
			.filter(|(a, b)| **a != *b)
			.count()
			> 200
	);
	if let Some(path) = std::env::var_os("OA_TEST_VIEWER_SCREENSHOT") {
		oa::image::save_rgba_file(&textured, WIDTH, HEIGHT, PathBuf::from(path), 95)?;
	}
	{
		let mut shared = model.shared.borrow_mut();
		shared.environment_path.clear();
		shared.view.studio.set_environment_file(&runtime, None)?;
		assert!(!shared.view.studio.has_environment());
		shared.view.dirty = true;
	}
	draw(&mut ui, &mut model)?;
	assert_eq!(left(&procedural), left(&draw(&mut ui, &mut model)?));
	ui.close()?;
	model.close()?;
	Ok(())
}

#[test]
fn outliner_rows_follow_expansion_and_kind_icons() {
	use oa::render::{Scene, SceneMesh, SceneMeshId, SceneNode, SceneNodeId};

	fn node(id: u64, name: &str, parent: u64, mesh: u64) -> SceneNode {
		SceneNode {
			id: SceneNodeId(id),
			name: name.to_string(),
			parent: SceneNodeId(parent),
			mesh: SceneMeshId(mesh),
			material: None,
			local_transform: oa::Transform::default(),
			visible: true,
		}
	}
	let scene = Scene {
		meshes: vec![SceneMesh {
			id: SceneMeshId(1),
			name: "heroMesh".to_string(),
			data: Default::default(),
		}],
		materials: Vec::new(),
		nodes: vec![
			node(1, "root", 0, 0),
			node(2, "hero", 1, 1),
			node(3, "armature", 1, 0),
			node(4, "lamp", 0, 0),
		],
	};
	let mut rows = scene_rows(&scene);
	// Depth-first emission keeps sibling order.
	assert_eq!(outliner_rows(&rows), [0, 1, 2, 3]);
	// Collapsing a parent hides its descendants but not its siblings.
	rows[0].expanded = false;
	assert_eq!(outliner_rows(&rows), [0, 3]);
	rows[0].expanded = true;
	// Kind icons follow mesh/children/transform classification.
	assert_eq!(node_icon(&scene.nodes[1], false).0, oa::ui::UiIcon::Mesh);
	assert_eq!(node_icon(&scene.nodes[0], true).0, oa::ui::UiIcon::Group);
	assert_eq!(node_icon(&scene.nodes[3], false).0, oa::ui::UiIcon::Node);
	assert_eq!(node_label(&scene.nodes[1], 1), "hero");
}

#[test]
#[ignore = "requires a Vulkan raster device"]
fn imgui_outliner_filter_retains_input_and_restores_rows_on_escape() -> Result<()> {
	use oa::input::{InputEvent, Key};

	const WIDTH: u32 = 820;
	const HEIGHT: u32 = 600;
	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| oa::DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
		.join("test/fixtures/render/static-inspection.glb");
	let viewport = content_rect(WIDTH, HEIGHT, 1.0);
	let config = ViewerConfig::default();
	let mut model = ModelMode::open(&runtime, &path, viewport, Default::default())?;
	let mut ui = Ui::init_with_style(&runtime, WIDTH, HEIGHT, config.style.clone())?;
	let draw = |ui: &mut Ui<'_>, model: &mut ModelMode<'_>| -> Result<Vec<u8>> {
		ui.begin_frame(16.0);
		model.render(ui, viewport, 1.0, &config)?;
		ui.end_frame();
		ui.render_rgba8()
	};
	// Render two frames so the Outliner scrollbar settles into steady state.
	let _ = draw(&mut ui, &mut model)?;
	let before = draw(&mut ui, &mut model)?;
	let dock_x = ((WIDTH - 4) as f32 * 0.76).round() as usize + 4;
	let field_y = viewport.y as usize + 28;
	for kind in [InputEventKind::MouseDown, InputEventKind::MouseUp] {
		let event = InputEvent {
			kind,
			button: 1,
			click_count: 1,
			mouse_x: (dock_x + 25) as f32,
			mouse_y: (field_y + 12) as f32,
			..Default::default()
		};
		assert!(model.handle_event(&event, true)?);
		draw(&mut ui, &mut model)?;
	}
	assert!(ui.text_input_rect().is_some());
	assert!(model.route_imgui_text_event(
		&InputEvent {
			kind: InputEventKind::KeyChar,
			text: String::from("nonexistent … é"),
			..Default::default()
		},
		|| None,
	));
	let filtered = draw(&mut ui, &mut model)?;
	let rows = |rgba: &[u8]| -> Vec<u8> {
		let stride = WIDTH as usize * 4;
		(field_y + 25 + 21..field_y + 130)
			.flat_map(|y| {
				rgba[y * stride + dock_x * 4..(y + 1) * stride]
					.iter()
					.copied()
			})
			.collect()
	};
	assert_ne!(rows(&before), rows(&filtered));
	let mut restored = Vec::new();
	for kind in [InputEventKind::KeyDown, InputEventKind::KeyUp] {
		assert!(model.route_imgui_text_event(
			&InputEvent {
				kind,
				key: Key::Escape,
				..Default::default()
			},
			|| None,
		));
		restored = draw(&mut ui, &mut model)?;
		assert!(ui.text_input_rect().is_none());
	}
	assert_eq!(rows(&before), rows(&restored));
	ui.close()?;
	model.close()?;
	Ok(())
}

#[test]
#[ignore = "requires a Vulkan raster device"]
fn imgui_workspace_splitter_drag_resizes_panes_and_sets_resize_cursor() -> Result<()> {
	use oa::input::InputEvent;

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| oa::DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
		.join("test/fixtures/render/static-inspection.glb");
	const WIDTH: u32 = 960;
	const HEIGHT: u32 = 640;
	let viewport = content_rect(WIDTH, HEIGHT, 1.0);
	let config = ViewerConfig::default();
	let mut model = ModelMode::open(&runtime, &path, viewport, Default::default())?;
	let mut ui = Ui::init_with_style(&runtime, WIDTH, HEIGHT, config.style.clone())?;
	let draw = |ui: &mut Ui<'_>, model: &mut ModelMode<'_>| -> Result<()> {
		ui.begin_frame(16.0);
		model.render(ui, viewport, 1.0, &config)?;
		ui.end_frame();
		let _ = ui.render_rgba8()?;
		Ok(())
	};
	draw(&mut ui, &mut model)?;

	// Horizontal splitter between Viewport (0.76) and right dock.
	let split_x = ((WIDTH - 4) as f32 * 0.76).round() + 2.0;
	let split_y = viewport.y as f32 + 200.0;
	let hover = InputEvent {
		kind: InputEventKind::MouseMove,
		mouse_x: split_x,
		mouse_y: split_y,
		..Default::default()
	};
	ui.route_event(&hover);
	model.handle_event(&hover, true)?;
	draw(&mut ui, &mut model)?;
	assert_eq!(ui.cursor(), oa::ui::UiCursor::ResizeHorizontal);

	// Drag splitter 80px left and verify cursor remains ResizeHorizontal and
	// the right dock widens (observed via splitter movement).
	for event in [
		InputEvent {
			kind: InputEventKind::MouseDown,
			button: 1,
			mouse_x: split_x,
			mouse_y: split_y,
			..Default::default()
		},
		InputEvent {
			kind: InputEventKind::MouseMove,
			mouse_x: split_x - 80.0,
			mouse_y: split_y,
			..Default::default()
		},
		InputEvent {
			kind: InputEventKind::MouseUp,
			button: 1,
			mouse_x: split_x - 80.0,
			mouse_y: split_y,
			..Default::default()
		},
	] {
		ui.route_event(&event);
		model.handle_event(&event, true)?;
		draw(&mut ui, &mut model)?;
	}
	// Hovering at the new splitter x should report ResizeHorizontal; old x should not.
	let check_new = InputEvent {
		kind: InputEventKind::MouseMove,
		mouse_x: split_x - 80.0,
		mouse_y: split_y,
		..Default::default()
	};
	ui.route_event(&check_new);
	model.handle_event(&check_new, true)?;
	draw(&mut ui, &mut model)?;
	assert_eq!(ui.cursor(), oa::ui::UiCursor::ResizeHorizontal);

	let check_old = InputEvent {
		kind: InputEventKind::MouseMove,
		mouse_x: split_x,
		mouse_y: split_y,
		..Default::default()
	};
	ui.route_event(&check_old);
	model.handle_event(&check_old, true)?;
	draw(&mut ui, &mut model)?;
	assert_eq!(ui.cursor(), oa::ui::UiCursor::Default);

	ui.close()?;
	model.close()?;
	Ok(())
}

#[test]
fn about_window_requests_close_on_escape_and_enter() {
	let mut about = crate::editor::ui::widget::about_modal::AboutModal::new();
	assert!(!about.take_close_requested());

	// Non-dismiss keys do not close the window.
	assert!(!about.handle_event(
		&InputEvent {
			kind: InputEventKind::KeyDown,
			key: Key::A,
			..Default::default()
		},
		true,
	));
	assert!(!about.take_close_requested());

	// Escape requests closing the undocked About window.
	assert!(about.handle_event(
		&InputEvent {
			kind: InputEventKind::KeyDown,
			key: Key::Escape,
			..Default::default()
		},
		true,
	));
	assert!(about.take_close_requested());

	// Enter also requests closing.
	about.reset();
	assert!(about.handle_event(
		&InputEvent {
			kind: InputEventKind::KeyDown,
			key: Key::Return,
			..Default::default()
		},
		true,
	));
	assert!(about.take_close_requested());
}

#[test]
fn split_tab_node_restores_editor_panels_to_expected_slots() {
	let mut root = WorkspaceNode::tabs(&[PANEL_VIEWPORT]);
	assert!(split_tab_node(
		&mut root,
		PANEL_VIEWPORT,
		UiDirection::Row,
		0.76,
		PANEL_OUTLINER,
		false,
	));
	assert!(split_tab_node(
		&mut root,
		PANEL_OUTLINER,
		UiDirection::Column,
		0.48,
		PANEL_PROPERTIES,
		false,
	));
	let WorkspaceNode::Split {
		direction: UiDirection::Row,
		first,
		second,
		..
	} = &root
	else {
		panic!("root should be a row split");
	};
	let WorkspaceNode::Tabs { tabs: left, .. } = &**first else {
		panic!("left side should be viewport leaf");
	};
	assert_eq!(left.as_slice(), &[PANEL_VIEWPORT.to_owned()]);
	let WorkspaceNode::Split {
		direction: UiDirection::Column,
		first: top,
		second: bottom,
		..
	} = &**second
	else {
		panic!("right side should be column split");
	};
	let WorkspaceNode::Tabs { tabs: outliner, .. } = &**top else {
		panic!("top-right should be outliner");
	};
	let WorkspaceNode::Tabs { tabs: props, .. } = &**bottom else {
		panic!("bottom-right should be properties");
	};
	assert_eq!(outliner.as_slice(), &[PANEL_OUTLINER.to_owned()]);
	assert_eq!(props.as_slice(), &[PANEL_PROPERTIES.to_owned()]);
}

#[test]
fn default_layout_includes_timeline_under_viewport() {
	let layout = crate::editor::default_layout();
	let WorkspaceNode::Split {
		direction: UiDirection::Row,
		first: left,
		second: right,
		..
	} = &layout
	else {
		panic!("default layout should be a row split");
	};
	let WorkspaceNode::Split {
		direction: UiDirection::Column,
		first: viewport_node,
		second: timeline_node,
		..
	} = &**left
	else {
		panic!("left side should split Viewport over Timeline");
	};
	assert!(matches!(
		&**viewport_node,
		WorkspaceNode::Tabs { tabs, .. } if tabs.as_slice() == [PANEL_VIEWPORT]
	));
	assert!(matches!(
		&**timeline_node,
		WorkspaceNode::Tabs { tabs, .. } if tabs.as_slice() == [PANEL_TIMELINE]
	));
	let WorkspaceNode::Split {
		direction: UiDirection::Column,
		first: outliner_node,
		second: props_node,
		..
	} = &**right
	else {
		panic!("right side should split Outliner over Properties");
	};
	assert!(matches!(
		&**outliner_node,
		WorkspaceNode::Tabs { tabs, .. } if tabs.as_slice() == [PANEL_OUTLINER, PANEL_NAMESPACES]
	));
	assert!(matches!(
		&**props_node,
		WorkspaceNode::Tabs { tabs, .. } if tabs.as_slice() == [PANEL_PROPERTIES, PANEL_ANILM]
	));
}

#[test]
#[ignore = "requires a Vulkan raster device"]
fn viewport_shading_opens_at_the_button_edge_and_toggles_joints() -> Result<()> {
	use oa::render::{Camera, ScenePostConfig};

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| oa::DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let mut ui = Ui::init(&runtime, 1024, 360)?;
	let rect = PixelRect::new(0, 0, 1024, 360);
	let mut viewport = ImguiViewport::new(false, None);
	let draw = |viewport: &mut ImguiViewport, ui: &mut Ui<'_>, joints_on| -> Result<bool> {
		ui.begin_frame(16.0);
		let action = viewport.draw(
			ui,
			rect,
			None,
			GlbDisplayMode::Wireframe,
			&ScenePostConfig::default(),
			false,
			false,
			false,
			false,
			false,
			false,
			joints_on,
			true,
			None,
			ViewportTool::Select,
			None,
			None,
			100,
			false,
			false,
			&Camera::new_orthographic(1.0, 1.0, 0.1, 10.0),
		)?;
		ui.end_frame();
		Ok(action.joints)
	};
	let click = |viewport: &mut ImguiViewport, ui: &mut Ui<'_>, [x, y]: [f32; 2], joints_on| {
		assert!(viewport.route_button(&InputEvent::mouse_down(x, y, 1, 1, 0), true));
		let pressed = draw(viewport, ui, joints_on)?;
		assert!(viewport.route_button(&InputEvent::mouse_up(x, y, 1, 0), true));
		Ok::<_, oa::Error>(draw(viewport, ui, joints_on)? || pressed)
	};

	draw(&mut viewport, &mut ui, true)?;
	let button = viewport.toolbar.shading.expect("Shading button");
	let edge = [
		button.x as f32 + button.w as f32 - 1.0,
		button.y as f32 + button.h as f32 - 1.0,
	];
	let checkbox = [
		button.x as f32 + 12.0,
		button.y as f32 + button.h as f32 + 12.0,
	];
	assert!(!viewport.blocks_viewport_pointer(checkbox[0], checkbox[1]));
	assert!(!click(&mut viewport, &mut ui, edge, true)?);
	assert!(
		viewport.blocks_viewport_pointer(checkbox[0], checkbox[1]),
		"clicking the edge should open the popup below the full toolbar button"
	);

	let mut joints_on = true;
	for expected in [false, true] {
		joints_on ^= click(&mut viewport, &mut ui, checkbox, joints_on)?;
		assert_eq!(joints_on, expected);
	}
	ui.close()
}

#[test]
#[ignore = "requires a Vulkan raster device"]
fn timeline_scrub_releases_shortcuts_but_frame_field_captures_text() -> Result<()> {
	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| oa::DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let fixture = tempfile::tempdir().expect("animation fixture directory");
	let path = fixture.path().join("triangle.gltf");
	std::fs::write(
		&path,
		r#"{
			"asset": {"version": "2.0"},
			"buffers": [{"uri": "triangle.bin", "byteLength": 74}],
			"bufferViews": [
				{"buffer": 0, "byteLength": 36},
				{"buffer": 0, "byteOffset": 36, "byteLength": 8},
				{"buffer": 0, "byteOffset": 44, "byteLength": 24},
				{"buffer": 0, "byteOffset": 68, "byteLength": 6}
			],
			"accessors": [
				{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0]},
				{"bufferView": 1, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0], "max": [1]},
				{"bufferView": 2, "componentType": 5126, "count": 2, "type": "VEC3"},
				{"bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR"}
			],
			"meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 3}]}],
			"nodes": [{"mesh": 0}],
			"scenes": [{"nodes": [0]}],
			"scene": 0,
			"animations": [{
				"channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
				"samplers": [{"input": 1, "output": 2}]
			}]
		}"#,
	)
	.expect("write glTF");
	let positions = [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
	let times = [0.0, 1.0];
	let translations = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
	let bytes: Vec<_> = positions
		.into_iter()
		.chain(times)
		.chain(translations)
		.flat_map(f32::to_le_bytes)
		.chain([0_u16, 1, 2].into_iter().flat_map(u16::to_le_bytes))
		.collect();
	std::fs::write(fixture.path().join("triangle.bin"), bytes).expect("write glTF buffer");
	let mut ui = Ui::init(&runtime, 640, 210)?;
	let mut model = ModelMode::open(
		&runtime,
		&path,
		PixelRect::new(0, 0, 640, 210),
		Default::default(),
	)?;
	let draw = |model: &ModelMode<'_>, ui: &mut Ui<'_>| -> Result<()> {
		ui.begin_frame(16.0);
		let mut shared = model.shared.borrow_mut();
		let timeline = shared.imgui_timeline.clone();
		timeline
			.borrow_mut()
			.draw(ui, PixelRect::new(0, 100, 640, 110), &mut shared)?;
		ui.end_frame();
		Ok(())
	};
	let click = |model: &mut ModelMode<'_>, ui: &mut Ui<'_>, x, y| -> Result<()> {
		model.handle_event(&InputEvent::mouse_down(x, y, 1, 1, 0), true)?;
		draw(model, ui)?;
		model.handle_event(&InputEvent::mouse_up(x, y, 1, 0), true)?;
		draw(model, ui)
	};
	let press = |model: &mut ModelMode<'_>, key, modifiers, repeat| -> Result<()> {
		let event = InputEvent::key_down(key, modifiers, repeat);
		assert!(
			!model.route_imgui_text_event(&event, || None),
			"Timeline swallowed {key:?} outside a text edit"
		);
		model.handle_event(&event, true)?;
		Ok(())
	};
	let shortcut = |model: &mut ModelMode<'_>, key| press(model, key, INPUT_MOD_NONE, false);

	draw(&model, &mut ui)?;
	click(&mut model, &mut ui, 200.0, 145.0)?; // Scrub the ruler.
	assert!(model.shared.borrow().view.playback.current_frame() > 0);
	shortcut(&mut model, Key::Space)?;
	assert!(model.shared.borrow().view.playback.is_playing());
	press(&mut model, Key::Space, INPUT_MOD_NONE, true)?;
	assert!(model.shared.borrow().view.playback.is_playing());
	shortcut(&mut model, Key::Space)?;
	assert!(!model.shared.borrow().view.playback.is_playing());
	for (key, tool) in [
		(Key::W, ViewportTool::Translate),
		(Key::E, ViewportTool::Rotate),
		(Key::R, ViewportTool::Scale),
		(Key::Q, ViewportTool::Select),
	] {
		shortcut(&mut model, key)?;
		assert_eq!(model.shared.borrow().active_tool, tool);
	}
	shortcut(&mut model, Key::Num4)?;
	assert_eq!(model.display_mode(), GlbDisplayMode::Wireframe);

	click(&mut model, &mut ui, 25.0, 190.0)?; // Edit Animation Start.
	assert!(ui.wants_text_input());
	let w = InputEvent::key_down(Key::W, INPUT_MOD_NONE, false);
	assert!(model.route_imgui_text_event(&w, || None));
	assert!(model.route_imgui_text_event(&InputEvent::key_up(Key::W, INPUT_MOD_NONE), || None));
	assert!(model.route_imgui_text_event(
		&InputEvent {
			kind: InputEventKind::KeyChar,
			text: "-5".to_owned(),
			..Default::default()
		},
		|| None,
	));
	draw(&model, &mut ui)?;
	click(&mut model, &mut ui, 200.0, 50.0)?; // Commit by clicking outside the Timeline.
	assert!(!ui.wants_text_input());
	assert_eq!(model.shared.borrow().view.playback.anim_start(), -5);
	shortcut(&mut model, Key::E)?;
	assert_eq!(model.shared.borrow().active_tool, ViewportTool::Rotate);

	let frame = model.shared.borrow().view.playback.current_frame();
	shortcut(&mut model, Key::Space)?;
	for (modifiers, next, previous) in [
		(INPUT_MOD_NONE, Key::Period, Key::Comma),
		(INPUT_MOD_SHIFT, Key::Period, Key::Comma),
		(INPUT_MOD_NONE, Key::Right, Key::Left),
	] {
		for (key, offsets) in [(next, [1, 2, 3]), (previous, [2, 1, 0])] {
			for (index, offset) in offsets.into_iter().enumerate() {
				press(&mut model, key, modifiers, index > 0)?;
				let shared = model.shared.borrow();
				assert_eq!(shared.view.playback.current_frame(), frame + offset);
				assert!(!shared.view.playback.is_playing());
			}
		}
	}
	let (start, end) = {
		let shared = model.shared.borrow();
		(
			shared.view.playback.playback_start(),
			shared.view.playback.playback_end(),
		)
	};
	for (key, endpoint) in [
		(Key::Down, end),
		(Key::Up, start),
		(Key::End, end),
		(Key::Home, start),
	] {
		shortcut(&mut model, key)?;
		assert_eq!(
			model.shared.borrow().view.playback.current_frame(),
			endpoint
		);
	}
	Ok(())
}

#[test]
#[ignore = "requires a Vulkan raster device"]
fn imgui_outliner_maya_blender_selection_navigation_rename_visibility_and_hierarchy() -> Result<()>
{
	use oa::input::{INPUT_MOD_CTRL, INPUT_MOD_SHIFT, InputEvent, Key};

	const WIDTH: u32 = 820;
	const HEIGHT: u32 = 820;
	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| oa::DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
		.join("test/fixtures/render/static-inspection.glb");
	let viewport = content_rect(WIDTH, HEIGHT, 1.0);
	let config = ViewerConfig::default();
	let mut model = ModelMode::open(&runtime, &path, viewport, Default::default())?;
	let mut ui = Ui::init_with_style(&runtime, WIDTH, HEIGHT, config.style.clone())?;
	let draw = |ui: &mut Ui<'_>, model: &mut ModelMode<'_>| -> Result<()> {
		ui.begin_frame(16.0);
		model.render(ui, viewport, 1.0, &config)?;
		ui.end_frame();
		let _ = ui.render_rgba8()?;
		Ok(())
	};
	draw(&mut ui, &mut model)?;
	draw(&mut ui, &mut model)?;

	let dock_x = ((WIDTH - 4) as f32 * 0.76).round() as usize + 4;
	let row_y = |ordinal: usize| -> f32 {
		(viewport.y as usize + 28 + 4 + 24 + 4 + 24 + (ordinal + VIEWPORT_ROWS.len()) * 25 + 12) as f32
	};
	let row_x = (dock_x + 100) as f32;

	let click_at =
		|ui: &mut Ui<'_>, model: &mut ModelMode<'_>, x: f32, y: f32, modifiers: u32| -> Result<()> {
			for (kind, button) in [
				(InputEventKind::MouseMove, 0),
				(InputEventKind::MouseDown, 1),
				(InputEventKind::MouseUp, 1),
			] {
				let event = InputEvent {
					kind,
					button,
					click_count: i32::from(button != 0),
					mouse_x: x,
					mouse_y: y,
					modifiers,
					..Default::default()
				};
				ui.route_event(&event);
				model.handle_event(&event, true)?;
				draw(ui, model)?;
			}
			Ok(())
		};
	let press_key =
		|ui: &mut Ui<'_>, model: &mut ModelMode<'_>, key: Key, modifiers: u32| -> Result<()> {
			for kind in [InputEventKind::KeyDown, InputEventKind::KeyUp] {
				let event = InputEvent {
					kind,
					key,
					modifiers,
					..Default::default()
				};
				ui.route_event(&event);
				model.handle_event(&event, true)?;
				draw(ui, model)?;
			}
			Ok(())
		};

	let emitted = outliner_rows(&model.shared.borrow().rows);
	assert!(
		emitted.len() >= 3,
		"fixture should expose at least 3 scene rows"
	);

	// 1. Plain LMB + Shift+LMB forward/shrinking/backward range selection.
	click_at(&mut ui, &mut model, row_x, row_y(0), 0)?;
	assert_eq!(model.shared.borrow().selected.nodes(), &[emitted[0]]);

	click_at(&mut ui, &mut model, row_x, row_y(2), INPUT_MOD_SHIFT)?;
	assert_eq!(
		model.shared.borrow().selected.nodes(),
		&[emitted[0], emitted[1], emitted[2]]
	);

	click_at(&mut ui, &mut model, row_x, row_y(1), INPUT_MOD_SHIFT)?;
	assert_eq!(
		model.shared.borrow().selected.nodes(),
		&[emitted[0], emitted[1]]
	);

	// Backward range from row 2 to row 0 ends with row 0 as active primary.
	click_at(&mut ui, &mut model, row_x, row_y(2), 0)?;
	click_at(&mut ui, &mut model, row_x, row_y(0), INPUT_MOD_SHIFT)?;
	assert_eq!(
		model.shared.borrow().selected.nodes(),
		&[emitted[2], emitted[1], emitted[0]]
	);
	assert_eq!(model.shared.borrow().selected.node(), Some(emitted[0]));

	// 2. Ctrl+LMB toggle and Ctrl+Shift+LMB additive range.
	click_at(&mut ui, &mut model, row_x, row_y(1), INPUT_MOD_CTRL)?;
	assert_eq!(
		model.shared.borrow().selected.nodes(),
		&[emitted[2], emitted[0]]
	);
	click_at(
		&mut ui,
		&mut model,
		row_x,
		row_y(1),
		INPUT_MOD_CTRL | INPUT_MOD_SHIFT,
	)?;
	assert!(model.shared.borrow().selected.contains_node(emitted[1]));

	// 3. Empty-space click below tree clears selection; Ctrl+A selects all visible rows.
	let empty_y = row_y(emitted.len()) + 16.0;
	click_at(&mut ui, &mut model, row_x, empty_y, 0)?;
	assert_eq!(model.shared.borrow().selected, ModelSelection::Empty);

	press_key(&mut ui, &mut model, Key::A, INPUT_MOD_CTRL)?;
	assert_eq!(model.shared.borrow().selected.nodes(), emitted.as_slice());

	// 4. Keyboard navigation: Home, Down, Shift+Down, Up, End.
	press_key(&mut ui, &mut model, Key::Home, 0)?;
	assert_eq!(model.shared.borrow().selected.nodes(), &[emitted[0]]);
	press_key(&mut ui, &mut model, Key::Down, 0)?;
	assert_eq!(model.shared.borrow().selected.nodes(), &[emitted[1]]);
	press_key(&mut ui, &mut model, Key::Down, INPUT_MOD_SHIFT)?;
	assert_eq!(
		model.shared.borrow().selected.nodes(),
		&[emitted[1], emitted[2]]
	);
	press_key(&mut ui, &mut model, Key::Up, 0)?;
	assert_eq!(model.shared.borrow().selected.nodes(), &[emitted[1]]);
	press_key(&mut ui, &mut model, Key::End, 0)?;
	assert_eq!(
		model.shared.borrow().selected.nodes(),
		&[*emitted.last().expect("last row")]
	);

	// 5. Left/Right arrow expand/collapse, parent/child walk, and `F` reveal selected.
	let parent_pos = emitted
		.iter()
		.position(|&idx| model.shared.borrow().rows[idx].has_children)
		.expect("fixture should contain a parent node");
	let parent_idx = emitted[parent_pos];
	click_at(&mut ui, &mut model, row_x, row_y(parent_pos), 0)?;
	assert!(model.shared.borrow().rows[parent_idx].expanded);

	press_key(&mut ui, &mut model, Key::Left, 0)?;
	assert!(!model.shared.borrow().rows[parent_idx].expanded);
	press_key(&mut ui, &mut model, Key::Right, 0)?;
	assert!(model.shared.borrow().rows[parent_idx].expanded);
	// Right on already-expanded parent moves to first child.
	press_key(&mut ui, &mut model, Key::Right, 0)?;
	let first_child = model
		.shared
		.borrow()
		.selected
		.node()
		.expect("first child selected");
	assert_eq!(
		model.shared.borrow().rows[first_child].parent,
		Some(parent_idx)
	);
	// Left collapses an expanded branch first; a subsequent Left walks up to its parent.
	if model.shared.borrow().rows[first_child].has_children
		&& model.shared.borrow().rows[first_child].expanded
	{
		press_key(&mut ui, &mut model, Key::Left, 0)?;
		assert!(!model.shared.borrow().rows[first_child].expanded);
		assert_eq!(model.shared.borrow().selected.node(), Some(first_child));
	}
	press_key(&mut ui, &mut model, Key::Left, 0)?;
	assert_eq!(model.shared.borrow().selected.node(), Some(parent_idx));

	// Shift+Left recursively collapses the subtree; Shift+Right recursively expands it.
	press_key(&mut ui, &mut model, Key::Left, INPUT_MOD_SHIFT)?;
	assert!(!model.shared.borrow().rows[parent_idx].expanded);
	press_key(&mut ui, &mut model, Key::Right, INPUT_MOD_SHIFT)?;
	assert!(model.shared.borrow().rows[parent_idx].expanded);
	if model.shared.borrow().rows[first_child].has_children {
		assert!(model.shared.borrow().rows[first_child].expanded);
	}

	// Collapse parent, select hidden child, hover Outliner, and press `F` to reveal.
	press_key(&mut ui, &mut model, Key::Left, INPUT_MOD_SHIFT)?;
	assert!(!model.shared.borrow().rows[parent_idx].expanded);
	model
		.shared
		.borrow_mut()
		.selected
		.apply_nodes(&[first_child], SelectionOp::Replace);
	let hover_outliner = InputEvent {
		kind: InputEventKind::MouseMove,
		mouse_x: row_x,
		mouse_y: row_y(0),
		..Default::default()
	};
	model.handle_event(&hover_outliner, true)?;
	press_key(&mut ui, &mut model, Key::F, 0)?;
	assert!(model.shared.borrow().rows[parent_idx].expanded);

	// 6. Inline undoable rename via F2 + text input + Enter, Undo/Redo, and Escape cancel.
	let target_idx = first_child;
	let orig_name = model.shared.borrow().view.asset.scene().nodes[target_idx]
		.name
		.clone();
	press_key(&mut ui, &mut model, Key::F2, 0)?;
	assert!(ui.text_input_rect().is_some());
	assert!(model.route_imgui_text_event(
		&InputEvent {
			kind: InputEventKind::KeyChar,
			text: String::from("hero_mesh"),
			..Default::default()
		},
		|| None,
	));
	draw(&mut ui, &mut model)?;
	for kind in [InputEventKind::KeyDown, InputEventKind::KeyUp] {
		let _ = model.route_imgui_text_event(
			&InputEvent {
				kind,
				key: Key::Return,
				..Default::default()
			},
			|| None,
		);
		draw(&mut ui, &mut model)?;
	}
	assert_eq!(
		model.shared.borrow().view.asset.scene().nodes[target_idx].name,
		"hero_mesh"
	);
	assert!(model.undo_edit());
	assert_eq!(
		model.shared.borrow().view.asset.scene().nodes[target_idx].name,
		orig_name
	);
	assert!(model.redo_edit());
	assert_eq!(
		model.shared.borrow().view.asset.scene().nodes[target_idx].name,
		"hero_mesh"
	);

	// Escape cancels inline rename without mutating the node name.
	press_key(&mut ui, &mut model, Key::F2, 0)?;
	assert!(ui.text_input_rect().is_some());
	assert!(model.route_imgui_text_event(
		&InputEvent {
			kind: InputEventKind::KeyChar,
			text: String::from("should_cancel"),
			..Default::default()
		},
		|| None,
	));
	draw(&mut ui, &mut model)?;
	for kind in [InputEventKind::KeyDown, InputEventKind::KeyUp] {
		let _ = model.route_imgui_text_event(
			&InputEvent {
				kind,
				key: Key::Escape,
				..Default::default()
			},
			|| None,
		);
		draw(&mut ui, &mut model)?;
	}
	assert_eq!(
		model.shared.borrow().view.asset.scene().nodes[target_idx].name,
		"hero_mesh"
	);

	// 7. Undoable recursive Shift+Click Eye visibility and unparent-to-root.
	let eye_x = (WIDTH as usize - 16) as f32;
	let subtree = model.shared.borrow().subtree_indices(parent_idx);
	assert!(subtree.len() >= 2);
	click_at(
		&mut ui,
		&mut model,
		eye_x,
		row_y(parent_pos),
		INPUT_MOD_SHIFT,
	)?;
	for &idx in &subtree {
		assert!(!model.shared.borrow().view.asset.scene().nodes[idx].visible);
	}
	assert!(model.undo_edit());
	for &idx in &subtree {
		assert!(model.shared.borrow().view.asset.scene().nodes[idx].visible);
	}

	let child_id = model.shared.borrow().view.asset.scene().nodes[first_child].id;
	assert!(
		model
			.shared
			.borrow_mut()
			.unparent_outliner_node(first_child)?
	);
	let unparented_idx = model
		.shared
		.borrow()
		.node_index(child_id)
		.expect("unparented child index");
	assert_eq!(model.shared.borrow().rows[unparented_idx].parent, None);
	assert!(model.undo_edit());
	let restored_idx = model
		.shared
		.borrow()
		.node_index(child_id)
		.expect("restored child index");
	assert!(model.shared.borrow().rows[restored_idx].parent.is_some());

	ui.close()?;
	model.close()?;
	Ok(())
}

#[test]
#[ignore = "requires an available Vulkan graphics/compute device"]
fn move_tool_prefers_joints_over_meshes_with_xray_off() -> Result<()> {
	use crate::{anilm::recover_cmp_frames, editor::anilm::AnilmArtifact};
	use oa::vlm::INVERSE_TOLERANCE;

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| oa::DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let rect = PixelRect::new(0, 0, 1024, 640);
	let mut ui = Ui::init(&runtime, rect.w, rect.h)?;
	let path = Path::new(concat!(
		env!("CARGO_MANIFEST_DIR"),
		"/test/fixtures/render/static-inspection.glb"
	));
	let config = ViewerConfig {
		camera_preset: crate::editor::DEFAULT_CAMERA_PRESET,
		..ViewerConfig::default()
	};
	let navigation = CameraNavigationConfig::preset(config.camera_preset);
	let mut model = ModelMode::open(&runtime, path, rect, navigation)?;
	ui.begin_frame(16.0);
	model.render(&mut ui, rect, 1.0, &config)?;
	ui.end_frame();

	let (x, y, hit, direction) = {
		let shared = model.shared.borrow();
		let vp = shared.view.viewport_rect;
		let viewport = Viewport {
			x: vp.x as f32,
			y: vp.y as f32,
			width: vp.w as f32,
			height: vp.h as f32,
			min_depth: 0.0,
			max_depth: 1.0,
		};
		let mut points = (1..20).flat_map(|row| (2..18).map(move |col| (col, row)));
		points
			.find_map(|(col, row)| {
				let x = viewport.x + viewport.width * col as f32 / 20.0;
				let y = viewport.y + viewport.height * row as f32 / 20.0;
				if shared.imgui.blocks_viewport_pointer(x, y) {
					return None;
				}
				let ray = shared
					.view
					.orbit
					.camera
					.try_view_ray(viewport, x, y, INVERSE_TOLERANCE)?;
				let hit = pick_node(shared.view.asset.scene(), ray, INVERSE_TOLERANCE)?;
				Some((x, y, hit, ray.direction))
			})
			.expect("fixture has a pickable mesh")
	};
	for (key, tool) in [
		(Key::E, ViewportTool::Rotate),
		(Key::R, ViewportTool::Scale),
		(Key::W, ViewportTool::Translate),
	] {
		model.handle_event(&InputEvent::key_down(key, INPUT_MOD_NONE, false), true)?;
		assert_eq!(model.shared.borrow().active_tool, tool);
		model.handle_event(&InputEvent::key_down(key, INPUT_MOD_NONE, true), true)?;
		assert_eq!(model.shared.borrow().active_tool, tool);
		model.handle_event(&InputEvent::key_down(key, INPUT_MOD_NONE, false), true)?;
		assert_eq!(model.shared.borrow().active_tool, ViewportTool::Select);
	}

	let move_button = model.shared.borrow().imgui.toolbar.tool_buttons[1].expect("Move button");
	let bx = move_button.x as f32 + move_button.w as f32 * 0.5;
	let by = move_button.y as f32 + move_button.h as f32 * 0.5;
	for tool in [ViewportTool::Translate, ViewportTool::Select] {
		for event in [
			InputEvent::mouse_down(bx, by, 1, 1, INPUT_MOD_NONE),
			InputEvent::mouse_up(bx, by, 1, INPUT_MOD_NONE),
		] {
			model.handle_event(&event, true)?;
			ui.begin_frame(16.0);
			model.render(&mut ui, rect, 1.0, &config)?;
			ui.end_frame();
		}
		assert_eq!(model.shared.borrow().active_tool, tool);
	}

	let joint = {
		let mut shared = model.shared.borrow_mut();
		let mut features = vec![0.0_f32; 2 * 263];
		for frame in features.as_chunks_mut::<263>().0 {
			frame[3] = 0.9;
		}
		shared.apply_anilm_artifact(AnilmArtifact {
			prompt: "test pose".to_owned(),
			new_skeleton: true,
			frames: recover_cmp_frames(&features, 2)?,
			elapsed_secs: 0.0,
		})?;
		let joint = shared.view.asset.animation().skeletons[0].joint_nodes[0].unwrap();
		let rig = shared.rows[joint].parent.unwrap();
		let pelvis = shared.view.asset.animation().skeleton_world_matrices(0)[0].translation_part();
		let rig_transform = &mut shared.view.asset.node_mut(rig).unwrap().local_transform;
		rig_transform.set_position(rig_transform.position() + hit.point + direction * 0.1 - pelvis);
		shared.view.asset.sync_skeletons_from_scene();
		shared.view.show_joints = false;
		shared.selected = ModelSelection::Empty;
		joint
	};
	model.handle_event(&InputEvent::key_down(Key::Q, INPUT_MOD_NONE, false), true)?;
	model.handle_event(&InputEvent::mouse_move(x, y, 0), true)?;
	assert_eq!(model.shared.borrow().hovered_node, Some(joint));
	model.handle_event(&InputEvent::mouse_down(x, y, 1, 1, 0), true)?;
	model.handle_event(&InputEvent::mouse_up(x, y, 1, 0), true)?;
	assert_eq!(model.shared.borrow().selected.nodes(), &[joint]);
	model.shared.borrow_mut().selected = ModelSelection::Empty;
	model.handle_event(&InputEvent::key_down(Key::W, INPUT_MOD_NONE, false), true)?;

	let position = |model: &ModelMode<'_>, index| {
		let shared = model.shared.borrow();
		let node: &SceneNode = &shared.view.asset.scene().nodes[index];
		node.local_transform.position()
	};
	for node in [joint, hit.node] {
		let before = position(&model, node);
		let eye = model.shared.borrow().view.orbit.camera.position();
		model.handle_event(&InputEvent::mouse_down(x, y, 1, 1, 0), true)?;
		let shared = model.shared.borrow();
		assert_eq!(shared.selected.nodes(), &[node]);
		assert!(shared.tool_is_dragging());
		assert!(shared.marquee.is_none());
		assert!(!shared.view.playback.is_playing());
		drop(shared);
		model.handle_event(&InputEvent::key_down(Key::W, INPUT_MOD_NONE, false), true)?;
		model.handle_event(&InputEvent::mouse_down(x, y, 2, 1, INPUT_MOD_ALT), true)?;
		model.handle_event(
			&InputEvent {
				mouse_dx: 30.0,
				..InputEvent::mouse_move(x + 30.0, y, INPUT_MOD_ALT)
			},
			true,
		)?;
		model.handle_event(&InputEvent::mouse_up(x + 30.0, y, 2, INPUT_MOD_ALT), true)?;
		model.handle_event(&InputEvent::mouse_up(x + 30.0, y, 1, 0), true)?;
		assert_eq!(model.shared.borrow().view.orbit.camera.position(), eye);
		assert!((position(&model, node) - before).length() > 1.0e-3);
		assert!(model.undo_edit());
		assert_eq!(position(&model, node), before);

		let mut shared = model.shared.borrow_mut();
		shared.selected = ModelSelection::Empty;
		if node == joint {
			let rig = shared.rows[joint].parent.unwrap();
			shared.view.asset.set_visible(rig, false);
		}
	}

	// A stationary Alt+LMB belongs to navigation too, even over a pickable mesh.
	model.handle_event(&InputEvent::mouse_down(x, y, 1, 1, INPUT_MOD_ALT), true)?;
	model.handle_event(&InputEvent::mouse_up(x, y, 1, INPUT_MOD_ALT), true)?;
	assert!(model.shared.borrow().selected.nodes().is_empty());

	let mesh_before = position(&model, hit.node);
	for button in [1, 2, 3] {
		let eye = model.shared.borrow().view.orbit.camera.position();
		model.handle_event(
			&InputEvent::mouse_down(x, y, button, 1, INPUT_MOD_ALT),
			true,
		)?;
		let shared = model.shared.borrow();
		assert!(shared.view.orbit.is_dragging());
		assert!(!shared.tool_is_dragging());
		assert!(shared.marquee.is_none());
		drop(shared);
		model.handle_event(
			&InputEvent {
				mouse_dx: 30.0,
				..InputEvent::mouse_move(x + 30.0, y, INPUT_MOD_ALT)
			},
			true,
		)?;
		model.handle_event(
			&InputEvent::mouse_up(x + 30.0, y, button, INPUT_MOD_ALT),
			true,
		)?;
		let shared = model.shared.borrow();
		assert_ne!(shared.view.orbit.camera.position(), eye);
		assert_eq!(shared.active_tool, ViewportTool::Translate);
		assert!(!shared.view.orbit.is_dragging());
		assert!(shared.selected.nodes().is_empty());
	}
	assert_eq!(position(&model, hit.node), mesh_before);
	ui.close()?;
	model.close()
}

#[test]
#[ignore = "requires an available Vulkan graphics/compute device"]
fn anilm_editor_creates_reuses_and_undoes_generated_skeletons() -> Result<()> {
	use crate::anilm::recover_cmp_frames;
	use crate::editor::anilm::AnilmArtifact;
	use oa::DeviceSelection;

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;
	let mut model = ModelMode::open(
		&runtime,
		Path::new(concat!(
			env!("CARGO_MANIFEST_DIR"),
			"/test/fixtures/render/static-inspection.glb"
		)),
		oa::PixelRect::new(0, 0, 320, 240),
		CameraNavigationConfig::default(),
	)?;

	let make_artifact =
		|prompt: &str, frames: usize, new_skeleton: bool, root_dx: f32| -> Result<AnilmArtifact> {
			let mut features = vec![0.0_f32; frames * 263];
			for f in 0..frames {
				features[f * 263 + 1] = root_dx;
				features[f * 263 + 3] = 0.9;
				features[f * 263 + 11] = 1.4;
			}
			Ok(AnilmArtifact {
				prompt: prompt.to_owned(),
				new_skeleton,
				frames: recover_cmp_frames(&features, frames)?,
				elapsed_secs: 0.42,
			})
		};

	// 1. Initial generation with new_skeleton=false creates the first AniLM_Rig.
	{
		let mut shared = model.shared.borrow_mut();
		assert_eq!(shared.view.asset.animation().skeletons.len(), 0);
		let summary = shared.apply_anilm_artifact(make_artifact("right punch", 8, false, 0.1)?)?;
		assert!(summary.contains("8 frames"));
		assert!(summary.contains("anim1:rig"));
		assert_eq!(shared.view.asset.animation().skeletons.len(), 1);
		assert_eq!(shared.view.asset.animation().clips.len(), 1);
		assert_eq!(shared.view.asset.animation().clips[0].end_frame, 7);
		assert!(shared.view.show_joints);
		assert!(shared.view.playback.is_playing());
	}

	// 2. Second generation with new_skeleton=false reuses the existing skeleton.
	{
		let mut shared = model.shared.borrow_mut();
		let summary = shared.apply_anilm_artifact(make_artifact("left kick", 12, false, 0.1)?)?;
		assert!(summary.contains("12 frames"));
		assert_eq!(
			shared.view.asset.animation().skeletons.len(),
			1,
			"new_skeleton=false must keep one skeleton in the scene"
		);
		assert_eq!(shared.view.asset.animation().clips.len(), 1);
		assert_eq!(shared.view.asset.animation().clips[0].end_frame, 11);
		assert_eq!(
			shared.view.asset.animation().clips[0].name,
			"anim1:left kick"
		);
	}

	// 3. Third generation with new_skeleton=true spawns anim2:rig alongside anim1:rig.
	{
		let mut shared = model.shared.borrow_mut();
		let summary = shared.apply_anilm_artifact(make_artifact("jump spin", 16, true, -0.1)?)?;
		assert!(summary.contains("anim2:rig"));
		assert_eq!(
			shared.view.asset.animation().skeletons.len(),
			2,
			"new_skeleton=true must add a second skeleton"
		);
		assert_eq!(shared.view.asset.animation().clips.len(), 2);
		assert_eq!(shared.view.asset.animation().clips[1].end_frame, 15);
		// DCC scene playback spans the longest active clip and drives BOTH skeletons together.
		assert_eq!(shared.view.playback.anim_end(), 15);
		let rig2_idx = shared
			.view
			.asset
			.scene()
			.nodes
			.iter()
			.position(|n| n.name == "anim2:rig")
			.expect("anim2:rig root");
		shared
			.view
			.asset
			.node_mut(rig2_idx)
			.expect("rig2 node")
			.local_transform
			.set_position(oa::vlm::Vec3 {
				x: 2.0,
				y: 0.0,
				z: 0.0,
			});
		shared.view.playback.set_frame(5.0);
		shared.view.evaluate_current_animation();
		let rig0_x = shared.view.asset.animation().skeleton_world_matrices(0)[0]
			.translation_part()
			.x;
		let rig1_x = shared.view.asset.animation().skeleton_world_matrices(1)[0]
			.translation_part()
			.x;
		assert!(
			(rig0_x - 0.5).abs() < 1e-3,
			"skeleton 0 must animate simultaneously (got x={rig0_x})"
		);
		assert!(
			(rig1_x - 1.5).abs() < 1e-3,
			"skeleton 1 must animate simultaneously while preserving root offset (got x={rig1_x})"
		);
	}

	// 3b. Marquee rectangle selection over the viewport selects skeleton joints.
	{
		let mut shared = model.shared.borrow_mut();
		let bounds = shared
			.view
			.asset
			.animation()
			.skeleton_bounds()
			.expect("skeleton bounds");
		shared.view.frame_bounds(bounds, true)?;
		let vp_rect = oa::PixelRect::new(0, 0, 640, 480);
		let marquee = oa::ui::imgui::Rect::new([0.0, 0.0], [640.0, 480.0]);
		let hits = pick_nodes_and_joints_in_rect(&shared.view, &shared.rows, vp_rect, marquee);
		let joint_hits = hits
			.iter()
			.filter(|&&idx| {
				let id = shared.view.asset.scene().nodes[idx].id;
				shared.view.asset.animation().joint_for_node(id).is_some()
			})
			.count();
		assert!(
			joint_hits >= 22,
			"marquee over skeleton must select its joints (got {joint_hits})"
		);
	}

	// 3c. Ctrl+G creates an empty group when nothing is selected, or groups
	//     selected skeletons/joints under a new root group with Undo/Redo.
	{
		model.shared.borrow_mut().selected = ModelSelection::Empty;
		assert!(model.route_imgui_text_event(
			&InputEvent {
				kind: InputEventKind::KeyDown,
				key: Key::G,
				modifiers: INPUT_MOD_CTRL,
				..Default::default()
			},
			|| None,
		));
		{
			let shared = model.shared.borrow();
			let g_idx = shared
				.view
				.asset
				.scene()
				.nodes
				.iter()
				.position(|n| n.name == "group1")
				.expect("empty Ctrl+G must create group1");
			assert_eq!(
				shared.view.asset.scene().nodes[g_idx].parent,
				SceneNodeId(0)
			);
			assert_eq!(shared.selected, ModelSelection::Nodes(vec![g_idx]));
		}
		assert!(model.undo_edit());
		assert!(
			!model
				.shared
				.borrow()
				.view
				.asset
				.scene()
				.nodes
				.iter()
				.any(|n| n.name == "group1")
		);

		let (rig0_pelvis, rig1_root) = {
			let shared = model.shared.borrow();
			let p0 = shared.view.asset.animation().skeletons[0].joint_nodes[0].expect("rig0 pelvis node");
			let r1 = shared.view.asset.animation().skeletons[1]
				.root_node
				.expect("rig1 root node");
			(p0, r1)
		};
		model.shared.borrow_mut().selected = ModelSelection::Nodes(vec![rig0_pelvis, rig1_root]);
		assert!(model.route_imgui_text_event(
			&InputEvent {
				kind: InputEventKind::KeyDown,
				key: Key::G,
				modifiers: INPUT_MOD_CTRL,
				..Default::default()
			},
			|| None,
		));
		{
			let mut shared = model.shared.borrow_mut();
			let g_idx = shared
				.view
				.asset
				.scene()
				.nodes
				.iter()
				.position(|n| n.name == "group1")
				.expect("grouped Ctrl+G must create group1");
			let g_id = shared.view.asset.scene().nodes[g_idx].id;
			let r0_idx = shared.view.asset.animation().skeletons[0]
				.root_node
				.expect("remapped rig0 root");
			let r1_idx = shared.view.asset.animation().skeletons[1]
				.root_node
				.expect("remapped rig1 root");
			assert_eq!(shared.view.asset.scene().nodes[r0_idx].parent, g_id);
			assert_eq!(shared.view.asset.scene().nodes[r1_idx].parent, g_id);
			shared.view.playback.set_frame(5.0);
			shared.view.evaluate_current_animation();
			assert_eq!(shared.view.asset.animation().skeletons.len(), 2);
		}
		assert!(model.undo_edit());
	}

	// 4. Undo / Redo cleanly reverts and reapplies skeleton & clip snapshots.
	assert!(model.undo_edit());
	{
		let shared = model.shared.borrow();
		assert_eq!(shared.view.asset.animation().skeletons.len(), 1);
		assert_eq!(shared.view.asset.animation().clips.len(), 1);
		assert_eq!(shared.view.asset.animation().clips[0].end_frame, 11);
	}
	assert!(model.redo_edit());
	{
		let shared = model.shared.borrow();
		assert_eq!(shared.view.asset.animation().skeletons.len(), 2);
		assert_eq!(shared.view.asset.animation().clips.len(), 2);
		assert_eq!(shared.view.asset.animation().clips[1].end_frame, 15);
	}

	// 5. Select anim2:rig and press Delete — must delete the skeleton & its
	//    clip while keeping anim1:rig intact, and Undo must restore it.
	let rig2_node = model
		.shared
		.borrow()
		.view
		.asset
		.scene()
		.nodes
		.iter()
		.position(|n| n.name == "anim2:rig")
		.expect("anim2:rig node");
	model.shared.borrow_mut().selected = ModelSelection::Nodes(vec![rig2_node]);
	let _ = model.handle_event(
		&InputEvent {
			kind: InputEventKind::KeyDown,
			key: Key::Delete,
			..Default::default()
		},
		true,
	)?;
	{
		let shared = model.shared.borrow();
		assert_eq!(shared.view.asset.animation().skeletons.len(), 1);
		assert_eq!(shared.view.asset.animation().clips.len(), 1);
		assert!(
			!shared
				.view
				.asset
				.scene()
				.nodes
				.iter()
				.any(|n| n.name == "anim2:rig")
		);
	}
	assert!(model.undo_edit());
	assert_eq!(
		model.shared.borrow().view.asset.animation().skeletons.len(),
		2
	);
	assert!(model.redo_edit());
	assert_eq!(
		model.shared.borrow().view.asset.animation().skeletons.len(),
		1
	);

	// 6. Deleting a non-skeleton scene node also works with Undo.
	let nodes_before = model.shared.borrow().view.asset.scene().nodes.len();
	let mesh_node = model
		.shared
		.borrow()
		.view
		.asset
		.scene()
		.nodes
		.iter()
		.position(|n| n.mesh.0 != 0)
		.expect("static-inspection mesh node");
	model.shared.borrow_mut().selected = ModelSelection::Nodes(vec![mesh_node]);
	let _ = model.handle_event(
		&InputEvent {
			kind: InputEventKind::KeyDown,
			key: Key::Delete,
			..Default::default()
		},
		true,
	)?;
	assert!(model.shared.borrow().view.asset.scene().nodes.len() < nodes_before);
	assert!(model.undo_edit());
	assert_eq!(
		model.shared.borrow().view.asset.scene().nodes.len(),
		nodes_before
	);

	// 7. Render the full workspace with Properties first, switch to the AniLM
	//    tab, click the full-width multiline Prompt card, and verify multiline
	//    typing lands in AniLM rather than being swallowed by hidden Properties.
	let mut ui = Ui::init(&runtime, 1280, 720)?;
	let full = content_rect(1280, 720, 1.0);
	let cfg = ViewerConfig::default();
	let draw_ws = |ui: &mut Ui<'_>, model: &mut ModelMode<'_>| -> Result<()> {
		ui.begin_frame(16.0);
		model.render(ui, full, 1.0, &cfg)?;
		ui.end_frame();
		Ok(())
	};
	draw_ws(&mut ui, &mut model)?;
	// Click the "AniLM" tab (second tab in the Properties/AniLM tab bar on the right).
	let tab_x = (1280.0 * 0.76) + 125.0;
	let tab_y = full.y as f32 + (full.h as f32 * 0.48) + 14.0;
	for kind in [
		InputEventKind::MouseMove,
		InputEventKind::MouseDown,
		InputEventKind::MouseUp,
	] {
		let _ = model.handle_event(
			&InputEvent {
				kind,
				mouse_x: tab_x,
				mouse_y: tab_y,
				button: 1,
				..Default::default()
			},
			true,
		)?;
		draw_ws(&mut ui, &mut model)?;
	}
	// Click inside the full-width multiline Prompt box near the top of the AniLM pane.
	let prompt_x = (1280.0 * 0.76) + 140.0;
	let prompt_y = tab_y + 72.0;
	for kind in [
		InputEventKind::MouseMove,
		InputEventKind::MouseDown,
		InputEventKind::MouseUp,
	] {
		let _ = model.handle_event(
			&InputEvent {
				kind,
				mouse_x: prompt_x,
				mouse_y: prompt_y,
				button: 1,
				..Default::default()
			},
			true,
		)?;
		draw_ws(&mut ui, &mut model)?;
	}
	assert!(
		ui.wants_text_input(),
		"clicking the AniLM Prompt multiline field must activate text input"
	);
	assert!(
		model.route_imgui_text_event(
			&InputEvent {
				kind: InputEventKind::KeyChar,
				text: "right punch".to_owned(),
				..Default::default()
			},
			|| None,
		),
		"AniLM Prompt field must consume typed characters"
	);
	draw_ws(&mut ui, &mut model)?;
	for kind in [InputEventKind::KeyDown, InputEventKind::KeyUp] {
		let _ = model.route_imgui_text_event(
			&InputEvent {
				kind,
				key: Key::Return,
				..Default::default()
			},
			|| None,
		);
		draw_ws(&mut ui, &mut model)?;
	}
	assert!(model.route_imgui_text_event(
		&InputEvent {
			kind: InputEventKind::KeyChar,
			text: "then dodge".to_owned(),
			..Default::default()
		},
		|| None,
	));
	draw_ws(&mut ui, &mut model)?;
	{
		let shared = model.shared.borrow();
		let panel = shared.imgui_anilm.borrow();
		assert_eq!(panel.prompt(), "right punch\nthen dodge");
		assert!((panel.length_secs() - 5.0).abs() < 1e-4);
		assert_eq!(panel.seed(), 42);
	}
	ui.close()?;
	model.close()?;
	Ok(())
}

#[test]
#[ignore = "requires an available Vulkan graphics/compute device"]
fn empty_editor_scene_and_usd_export_all_and_selection_round_trip() -> Result<()> {
	use crate::anilm::recover_cmp_frames;
	use crate::editor::anilm::AnilmArtifact;
	use oa::{DeviceSelection, anim::AnimWrapMode, render::load_usd};

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;

	// 1. Open a brand-new empty Editor scene (default persp + ibl, zero nodes).
	let slot = RefCell::new(None);
	let create = |view| -> Box<dyn ModelWorkspace> {
		let editor = EditorWorkspace::new(view, crate::editor::default_layout());
		slot.replace(Some(editor.shared.clone()));
		Box::new(editor)
	};
	let mut empty_host = HostModel::open_empty(
		&runtime,
		oa::PixelRect::new(0, 0, 320, 240),
		CameraNavigationConfig::default(),
		Some(&create),
	)?;
	let empty_shared = slot.into_inner().expect("editor factory called");
	assert!(empty_shared.borrow().view.asset.scene().nodes.is_empty());
	assert!(empty_shared.borrow().rows.is_empty());

	// Generate two animated rigs directly into the empty scene and group them.
	let make_artifact =
		|prompt: &str, frames: usize, new_skeleton: bool, root_dx: f32| -> Result<AnilmArtifact> {
			let mut features = vec![0.0_f32; frames * 263];
			for f in 0..frames {
				features[f * 263 + 1] = root_dx;
				features[f * 263 + 3] = 0.9;
				features[f * 263 + 11] = 1.4;
			}
			Ok(AnilmArtifact {
				prompt: prompt.to_owned(),
				new_skeleton,
				frames: recover_cmp_frames(&features, frames)?,
				elapsed_secs: 0.25,
			})
		};
	{
		let mut shared = empty_shared.borrow_mut();
		let _ = shared.apply_anilm_artifact(make_artifact("punch", 12, false, 0.1)?)?;
		let _ = shared.apply_anilm_artifact(make_artifact("kick", 16, true, -0.1)?)?;
		let rig2_idx = shared
			.view
			.asset
			.scene()
			.nodes
			.iter()
			.position(|n| n.name == "anim2:rig")
			.expect("anim2:rig");
		shared
			.view
			.asset
			.node_mut(rig2_idx)
			.expect("rig2 node")
			.local_transform
			.set_position(oa::vlm::Vec3 {
				x: 2.0,
				y: 0.0,
				z: 0.0,
			});
		let rig0_idx = shared
			.view
			.asset
			.scene()
			.nodes
			.iter()
			.position(|n| n.name == "anim1:rig")
			.expect("anim1:rig");
		shared.selected = ModelSelection::Nodes(vec![rig0_idx, rig2_idx]);
		assert!(shared.group_selected_nodes());
	}

	// 2. Export All -> .usdz and verify round-trip through oa::render::load_usd.
	let dir = tempfile::tempdir().expect("usd export tempdir");
	let all_usdz = dir.path().join("scene_all.usdz");
	empty_shared.borrow().view.asset.export_usd(&all_usdz)?;
	let mut loaded_all = load_usd(&all_usdz)?;
	assert_eq!(loaded_all.animation().skeletons.len(), 2);
	assert!(
		loaded_all
			.scene()
			.nodes
			.iter()
			.any(|n| n.name == "anim1:rig")
	);
	assert!(
		loaded_all
			.scene()
			.nodes
			.iter()
			.any(|n| n.name == "anim2:rig")
	);
	assert_eq!(loaded_all.animation().skeleton_active_clip(0), Some(0));
	assert_eq!(loaded_all.animation().skeleton_active_clip(1), Some(1));
	assert_eq!(
		loaded_all.animation().skeletons[0].skeleton.joint_count(),
		22
	);
	assert_eq!(
		loaded_all.animation().skeletons[1].skeleton.joint_count(),
		22
	);
	assert_eq!(loaded_all.animation().clips.len(), 2);
	loaded_all.evaluate_animation(0, 5.0 / 20.0, AnimWrapMode::Clamp);
	let x0 = loaded_all.animation().skeleton_world_matrices(0)[0]
		.translation_part()
		.x;
	assert!((x0 - 0.5).abs() < 1e-3, "exported rig 0 x={x0}");
	loaded_all.evaluate_animation(1, 5.0 / 20.0, AnimWrapMode::Clamp);
	let x1 = loaded_all.animation().skeleton_world_matrices(1)[0]
		.translation_part()
		.x;
	assert!((x1 - 1.5).abs() < 1e-3, "exported rig 1 x={x1}");

	// 3. Export Selection (selecting a single joint of AniLM_Rig_2) -> .usda
	//    must promote to the complete 22-joint rig and exclude AniLM_Rig.
	let sel_usda = dir.path().join("rig2_only.usda");
	{
		let shared = empty_shared.borrow();
		let rig2_joint =
			shared.view.asset.animation().skeletons[1].joint_nodes[4].expect("rig2 knee joint");
		shared
			.view
			.asset
			.export_usd_selection(&sel_usda, &[rig2_joint])?;
	}
	let mut loaded_sel = load_usd(&sel_usda)?;
	assert_eq!(loaded_sel.animation().skeletons.len(), 1);
	assert_eq!(
		loaded_sel.animation().skeletons[0].skeleton.joint_count(),
		22
	);
	assert_eq!(loaded_sel.animation().clips.len(), 1);
	assert_eq!(loaded_sel.animation().clips[0].end_frame, 15);
	loaded_sel.evaluate_animation(0, 5.0 / 20.0, AnimWrapMode::Clamp);
	let sel_x = loaded_sel.animation().skeleton_world_matrices(0)[0]
		.translation_part()
		.x;
	assert!(
		(sel_x - 1.5).abs() < 1e-3,
		"selection export must preserve world offset (got x={sel_x})"
	);

	// 4. Also verify exporting a mesh + material scene round-trips cleanly.
	let mut mesh_model = ModelMode::open(
		&runtime,
		Path::new(concat!(
			env!("CARGO_MANIFEST_DIR"),
			"/test/fixtures/render/static-inspection.glb"
		)),
		oa::PixelRect::new(0, 0, 128, 128),
		CameraNavigationConfig::default(),
	)?;
	let mesh_usda = dir.path().join("mesh_export.usda");
	mesh_model
		.shared
		.borrow()
		.view
		.asset
		.export_usd(&mesh_usda)?;
	let loaded_mesh = load_usd(&mesh_usda)?;
	assert!(!loaded_mesh.scene().meshes.is_empty());
	assert!(!loaded_mesh.scene().nodes.is_empty());

	mesh_model.close()?;
	empty_host.close()?;
	Ok(())
}

#[test]
fn maya_namespace_path_utilities_match_maya_semantics() -> Result<()> {
	use oa::render::{
		display_namespace, join_namespace, namespace_depth, namespace_is_same_or_descendant,
		normalize_namespace, parent_namespace, rewrite_namespace_prefix, short_namespace,
		split_namespace,
	};

	assert_eq!(split_namespace("anim1:rig"), ("anim1", "rig"));
	assert_eq!(
		split_namespace("crowd:char1:pelvis"),
		("crowd:char1", "pelvis")
	);
	assert_eq!(split_namespace("rig"), ("", "rig"));
	assert_eq!(split_namespace(":rig"), ("", "rig"));

	assert_eq!(join_namespace("anim1", "rig"), "anim1:rig");
	assert_eq!(join_namespace("", "anim1:rig"), "rig");
	assert_eq!(join_namespace("char2", "anim1:pelvis"), "char2:pelvis");

	assert_eq!(parent_namespace("crowd:char1"), "crowd");
	assert_eq!(parent_namespace("crowd"), "");
	assert_eq!(short_namespace("crowd:char1"), "char1");
	assert_eq!(short_namespace(""), ":");
	assert_eq!(display_namespace(""), ":");
	assert_eq!(display_namespace("anim1"), ":anim1");
	assert_eq!(namespace_depth(""), 0);
	assert_eq!(namespace_depth("anim1"), 1);
	assert_eq!(namespace_depth("crowd:char1"), 2);

	assert!(namespace_is_same_or_descendant("crowd:char1", "crowd"));
	assert!(!namespace_is_same_or_descendant("crowd2", "crowd"));
	assert_eq!(
		rewrite_namespace_prefix("crowd:char1", "crowd", "actors").as_deref(),
		Some("actors:char1")
	);
	assert_eq!(normalize_namespace(":char_1:sub_2:")?, "char_1:sub_2");
	assert!(normalize_namespace("bad name!").is_err());
	assert!(normalize_namespace("1starts_with_digit").is_err());
	Ok(())
}

#[test]
#[ignore = "requires an available Vulkan graphics/compute device"]
fn maya_namespaces_editor_and_per_skeleton_unique_animations() -> Result<()> {
	use crate::anilm::recover_cmp_frames;
	use crate::editor::anilm::AnilmArtifact;
	use oa::{DeviceSelection, render::NamespaceDeleteMode};

	let device = std::env::var("OA_TEST_DEVICE_INDEX")
		.ok()
		.map(|index| DeviceSelection::Index(index.parse().expect("device index")))
		.unwrap_or_default();
	let runtime = Runtime::builder().devices(device).build()?;

	let slot = RefCell::new(None);
	let create = |view| -> Box<dyn ModelWorkspace> {
		let editor = EditorWorkspace::new(view, crate::editor::default_layout());
		slot.replace(Some(editor.shared.clone()));
		Box::new(editor)
	};
	let mut host = HostModel::open_empty(
		&runtime,
		oa::PixelRect::new(0, 0, 1280, 720),
		CameraNavigationConfig::default(),
		Some(&create),
	)?;
	let shared_rc = slot.into_inner().expect("editor factory called");

	let make_artifact =
		|prompt: &str, frames: usize, new_skeleton: bool, root_dx: f32| -> Result<AnilmArtifact> {
			let mut features = vec![0.0_f32; frames * 263];
			for f in 0..frames {
				features[f * 263 + 1] = root_dx;
				features[f * 263 + 3] = 0.9;
				features[f * 263 + 11] = 1.4;
			}
			Ok(AnilmArtifact {
				prompt: prompt.to_owned(),
				new_skeleton,
				frames: recover_cmp_frames(&features, frames)?,
				elapsed_secs: 0.1,
			})
		};

	// 1. Two skeletons get distinct Maya namespaces (anim1:rig, anim2:rig) and play
	//    their own unique animations simultaneously and independently.
	{
		let mut shared = shared_rc.borrow_mut();
		let _ = shared.apply_anilm_artifact(make_artifact("walk forward", 12, false, 0.1)?)?;
		let _ = shared.apply_anilm_artifact(make_artifact("step back", 16, true, -0.1)?)?;
		assert_eq!(shared.view.asset.animation().skeletons.len(), 2);
		assert_eq!(
			shared.view.asset.animation().skeleton_active_clip(0),
			Some(0)
		);
		assert_eq!(
			shared.view.asset.animation().skeleton_active_clip(1),
			Some(1)
		);
		assert_eq!(
			shared.view.asset.animation().skeletons[0].skeleton.name(),
			"anim1:rig"
		);
		assert_eq!(
			shared.view.asset.animation().skeletons[1].skeleton.name(),
			"anim2:rig"
		);
		assert!(
			shared
				.view
				.asset
				.scene()
				.nodes
				.iter()
				.any(|n| n.name == "anim1:pelvis")
		);
		assert!(
			shared
				.view
				.asset
				.scene()
				.nodes
				.iter()
				.any(|n| n.name == "anim2:pelvis")
		);

		// Holding skeleton 0 in Bind / Rest Pose must NOT affect skeleton 1's unique clip!
		shared.view.playback.set_frame(5.0);
		shared.view.select_skeleton_clip(0, None);
		shared.view.playback.set_frame(5.0);
		shared.view.evaluate_current_animation();
		let x0_rest = shared.view.asset.animation().skeleton_world_matrices(0)[0]
			.translation_part()
			.x;
		let x1_anim = shared.view.asset.animation().skeleton_world_matrices(1)[0]
			.translation_part()
			.x;
		assert!(
			x0_rest.abs() < 1e-3,
			"rig 0 should stay at rest x={x0_rest}"
		);
		assert!(
			(x1_anim + 0.5).abs() < 1e-3,
			"rig 1 must keep playing its own unique animation x={x1_anim}"
		);

		// Restoring skeleton 0's clip resumes BOTH unique animations simultaneously.
		shared.view.select_skeleton_clip(0, Some(0));
		shared.view.playback.set_frame(5.0);
		shared.view.evaluate_current_animation();
		let x0_anim = shared.view.asset.animation().skeleton_world_matrices(0)[0]
			.translation_part()
			.x;
		let x1_still = shared.view.asset.animation().skeleton_world_matrices(1)[0]
			.translation_part()
			.x;
		assert!((x0_anim - 0.5).abs() < 1e-3, "rig 0 resumed x={x0_anim}");
		assert!(
			(x1_still + 0.5).abs() < 1e-3,
			"rig 1 unchanged x={x1_still}"
		);

		// 2. Create namespace `char`, set as Current, generate a 3rd rig -> `char:rig`.
		let created = shared.create_namespace("", "char")?;
		assert_eq!(created, "char");
		shared.set_current_namespace("char")?;
		assert_eq!(shared.view.asset.current_namespace(), "char");
		let _ = shared.apply_anilm_artifact(make_artifact("idle wave", 10, true, 0.2)?)?;
		assert_eq!(shared.view.asset.animation().skeletons.len(), 3);
		assert_eq!(
			shared.view.asset.animation().skeletons[2].skeleton.name(),
			"char:rig"
		);
		assert_eq!(
			shared.view.asset.animation().clips[2].name,
			"char:idle wave"
		);

		// 3. Rename `anim1` -> `hero` updates nodes, joints, skeleton name, and clip (undoable).
		let renamed = shared.rename_namespace("anim1", "hero")?;
		assert_eq!(renamed, "hero");
		assert_eq!(
			shared.view.asset.animation().skeletons[0].skeleton.name(),
			"hero:rig"
		);
		assert_eq!(
			shared.view.asset.animation().clips[0].name,
			"hero:walk forward"
		);
		assert!(
			shared
				.view
				.asset
				.scene()
				.nodes
				.iter()
				.any(|n| n.name == "hero:pelvis")
		);
		assert!(shared.undo_edit());
		assert_eq!(
			shared.view.asset.animation().skeletons[0].skeleton.name(),
			"anim1:rig"
		);
		assert!(shared.redo_edit());
		assert_eq!(
			shared.view.asset.animation().skeletons[0].skeleton.name(),
			"hero:rig"
		);

		// 4. Select Contents & Move Selected to a new namespace `char2`.
		let count = shared.select_namespace_contents("anim2", true);
		assert_eq!(count, 23); // anim2:rig + 22 joints
		let _ = shared.create_namespace("", "char2")?;
		let moved = shared.move_selected_to_namespace("char2")?;
		assert_eq!(moved, 23);
		assert_eq!(
			shared.view.asset.animation().skeletons[1].skeleton.name(),
			"char2:rig"
		);
		assert_eq!(
			shared.view.asset.animation().clips[1].name,
			"char2:step back"
		);

		// 5. Delete `char` with MergeWithRoot -> `char:rig` moves into root `:` as `rig`.
		let merged = shared.delete_namespace("char", NamespaceDeleteMode::MergeWithRoot)?;
		assert_eq!(merged, 23);
		assert_eq!(shared.view.asset.current_namespace(), "");
		assert_eq!(
			shared.view.asset.animation().skeletons[2].skeleton.name(),
			"rig"
		);

		// 6. Delete `char2` with DeleteContents removes the skeleton + Undo restores it.
		let deleted = shared.delete_namespace("char2", NamespaceDeleteMode::DeleteContents)?;
		assert_eq!(deleted, 23);
		assert_eq!(shared.view.asset.animation().skeletons.len(), 2);
		assert!(shared.undo_edit());
		assert_eq!(shared.view.asset.animation().skeletons.len(), 3);
	}

	// 7. Render the Namespace Editor pane directly to confirm clean ImGui draw.
	let mut ui = Ui::init(&runtime, 640, 480)?;
	ui.begin_frame(16.0);
	{
		let mut shared = shared_rc.borrow_mut();
		let ns_pane = shared.imgui_namespaces.clone();
		ns_pane
			.borrow_mut()
			.draw(&mut shared, &mut ui, PixelRect::new(0, 0, 360, 480))?;
	}
	ui.end_frame();
	ui.close()?;
	host.close()?;
	Ok(())
}
