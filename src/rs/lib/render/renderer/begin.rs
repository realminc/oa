use super::*;

use smallvec::SmallVec;
use std::{
	cell::{Cell, RefCell},
	collections::HashMap,
	rc::Rc,
	sync::Arc,
};

use crate::{
	Error, Result, Runtime,
	render::material::{FlatColorMaterial, TextureHandle, UnlitMaterial},
	runtime::{MeshBuffer, NativeRgbaImage, SCENE_SHADOW_CASCADES, SceneShadowLayout},
};

use super::super::{
	Camera, MeshData, Scene, SceneDisplayMode, SceneModel, Texture, blit,
	texture::texture_from_rgba8_on,
};

impl<'runtime> Renderer<'runtime> {
	pub(crate) fn owns_frame(&self, frame: &RenderFrame) -> bool {
		frame
			.state
			.upgrade()
			.is_some_and(|state| Rc::ptr_eq(&state, &self.state))
			&& frame.texture.runtime().same_as(&self.runtime.handle())
	}

	/// Create a bounded headless target ring borrowing `runtime`.
	///
	/// When `max_vertex_count` / `max_index_count` are non-zero and the Runtime
	/// has a graphics queue, graphics pipelines and per-slot render targets are
	/// allocated. Mesh buffers are allocated when first needed.
	///
	/// # Errors
	///
	/// Returns an error for zero extent, zero or >4 target slots, invalid
	/// light/color config, a missing graphics queue when mesh capacity is
	/// requested, or device allocation failure.
	pub fn new(runtime: &'runtime Runtime, config: RendererConfig) -> Result<Self> {
		Self::new_with_readback(runtime, config, true)
	}

	/// Create a renderer for interactive GPU-presented viewports that never
	/// read full-resolution RGBA8 color frames back to host memory.
	#[cfg(feature = "viewer")]
	pub(crate) fn new_viewport(runtime: &'runtime Runtime, config: RendererConfig) -> Result<Self> {
		Self::new_with_readback(runtime, config, false)
	}

	pub(crate) fn new_with_readback(
		runtime: &'runtime Runtime,
		config: RendererConfig,
		color_readback: bool,
	) -> Result<Self> {
		validate_config(&config)?;
		let mesh_enabled =
			config.max_vertex_count > 0 && config.max_index_count > 0 && runtime.has_graphics();
		let handle = runtime.handle();

		let (
			pipeline,
			flat_color_pipeline,
			unlit_pipeline,
			unlit_descriptors,
			unlit_layouts,
			surface_pipeline,
			surface_wire_pipeline,
			surface_blend_pipeline,
			surface_cull_pipeline,
			surface_mrt_pipelines,
			scene_shadow_pipeline,
			scene_shadow_opaque_pipeline,
			selection_mask_pipeline,
			selection_mask_wire_pipeline,
			scene_gbuffer_pipeline,
			canvas_grid_pipeline,
			scene_grid_pipeline,
			scene_post_pipeline,
			post_descriptors,
			post_layouts,
			surface_descriptors,
			surface_layouts,
			transform_descriptors,
			transform_pipeline,
			skinning_descriptors,
			skinning_pipeline,
		) = if mesh_enabled {
			let vcl = handle.create_graphics_pipeline()?;
			let fc = handle.create_flat_color_pipeline()?;
			let unlit_layouts = handle.create_unlit_descriptor_layouts(false)?;
			let unlit_descriptors = handle.create_unlit_descriptor_arena(
				unlit_layouts.sampler_layout,
				config.target_slot_count,
				false,
			)?;
			let unlit = handle.create_unlit_pipeline(unlit_layouts.sampler_layout)?;
			let surface_layouts = handle.create_surface_descriptor_layouts()?;
			let surface_descriptors = handle
				.create_surface_descriptor_arena(surface_layouts.scene_layout, config.target_slot_count)?;
			let surface = handle.create_surface_pipeline(surface_layouts.scene_layout)?;
			// The blend pipeline reuses the opaque pipeline's layout.
			let surface_blend = handle.create_surface_blend_pipeline(surface.layout())?;
			let surface_cull = handle.create_surface_cull_pipeline(surface.layout())?;
			let surface_mrt = handle.create_surface_mrt_pipelines(surface.layout())?;
			let surface_wire = handle.create_surface_wire_pipeline(surface.layout())?;
			let scene_shadow = handle.create_scene_shadow_pipeline(surface.layout())?;
			let scene_shadow_opaque = handle.create_scene_shadow_opaque_pipeline(surface.layout())?;
			let selection_mask = handle.create_selection_mask_pipeline(surface.layout(), false)?;
			let selection_mask_wire = handle.create_selection_mask_pipeline(surface.layout(), true)?;
			let scene_gbuffer = handle.create_scene_gbuffer_pipeline(surface.layout())?;
			let canvas_grid = handle.create_canvas_grid_pipeline()?;
			let scene_grid = handle.create_scene_grid_pipeline()?;
			// The resolve also binds depth and selection mask for shader texel loads.
			let post_layouts = handle.create_unlit_descriptor_layouts(true)?;
			let post_descriptors = handle.create_unlit_descriptor_arena(
				post_layouts.sampler_layout,
				config.target_slot_count,
				true,
			)?;
			let scene_post = handle
				.create_scene_post_pipeline(post_layouts.sampler_layout, surface_layouts.scene_layout)?;
			let (transform_descriptors, transform_pipeline) =
				handle.create_scene_transform(config.target_slot_count)?;
			let (skinning_descriptors, skinning_pipeline) =
				handle.create_scene_skinning(config.target_slot_count)?;
			(
				Some(vcl),
				Some(fc),
				Some(unlit),
				Some(unlit_descriptors),
				Some(unlit_layouts),
				Some(surface),
				Some(surface_wire),
				Some(surface_blend),
				Some(surface_cull),
				Some(surface_mrt),
				Some(scene_shadow),
				Some(scene_shadow_opaque),
				Some(selection_mask),
				Some(selection_mask_wire),
				Some(scene_gbuffer),
				Some(canvas_grid),
				Some(scene_grid),
				Some(scene_post),
				Some(post_descriptors),
				Some(post_layouts),
				Some(surface_descriptors),
				Some(surface_layouts),
				Some(transform_descriptors),
				Some(Arc::new(transform_pipeline)),
				Some(skinning_descriptors),
				Some(Arc::new(skinning_pipeline)),
			)
		} else {
			(
				None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
				None, None, None, None, None, None, None, None, None, None, None,
			)
		};
		let scene_multisample = (|| {
			let Some(layouts) = &surface_layouts else {
				return Ok::<_, Error>(None);
			};
			let Some((supported, depth_resolve)) = handle.scene_multisample(config.width, config.height)
			else {
				return Ok(None);
			};
			Ok(Some(SceneMultisample {
				supported,
				depth_resolve,
				scene_layout: layouts.scene_layout,
				pipelines: RefCell::new(HashMap::new()),
			}))
		})()?;
		let white_texture = mesh_enabled
			.then(|| texture_from_rgba8_on(runtime, &[255, 255, 255, 255], 1, 1))
			.transpose()?;
		let dummy_depth = mesh_enabled
			.then(|| handle.create_depth_fallback_attachment())
			.transpose()?;
		let supports_indirect_cull = mesh_enabled && handle.supports_indirect_cull();
		let (hiz_descriptors, hiz_pipeline) = if mesh_enabled {
			let (hd, hp) = handle.create_scene_hiz(config.target_slot_count)?;
			(Some(hd), Some(hp))
		} else {
			(None, None)
		};
		let (cull_descriptors, cull_pipeline) = if supports_indirect_cull {
			let (cd, cp) = handle.create_scene_cull(config.target_slot_count)?;
			(Some(cd), Some(cp))
		} else {
			(None, None)
		};
		let (light_grid_descriptors, light_grid_pipeline) = if mesh_enabled {
			let (lgd, lgp) = handle.create_scene_light_grid(config.target_slot_count)?;
			(Some(lgd), Some(lgp))
		} else {
			(None, None)
		};
		let (temporal_descriptors, temporal_pipeline) = if mesh_enabled {
			let (td, tp) = handle.create_scene_temporal(config.target_slot_count)?;
			(Some(td), Some(tp))
		} else {
			(None, None)
		};
		let (scene_post_comp_pipeline, taa_descriptors, taa_pipeline, scene_velocity_pipeline) =
			if mesh_enabled {
				let comp_post = post_layouts
					.as_ref()
					.zip(surface_layouts.as_ref())
					.map(|(pl, sl)| {
						handle.create_scene_post_compute_resolve_pipeline(pl.sampler_layout, sl.scene_layout)
					})
					.transpose()?;
				let (td, tp) = handle.create_scene_taa(config.target_slot_count)?;
				let vp = handle.create_scene_velocity_pipeline()?;
				(comp_post, Some(td), Some(tp), Some(vp))
			} else {
				(None, None, None, None)
			};
		let (post_compute_descriptors, post_compute_pipelines) = if let Some(layouts) = &surface_layouts
		{
			let (pcd, pcp) =
				handle.create_scene_post_compute(layouts.scene_layout, config.target_slot_count)?;
			(Some(pcd), Some(pcp))
		} else {
			(None, None)
		};
		let (
			exposure_descriptors,
			exposure_hist_pipeline,
			exposure_adapt_pipeline,
			exposure_adapt_set,
			exposure_hist_buf,
			exposure_state_buf,
		) = if mesh_enabled {
			let (ed, hp, ap) = handle.create_scene_exposure(config.target_slot_count)?;
			let hist_buf = handle.allocate_device_local_mesh_buffer(
				256 * 4,
				vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT | vk::BufferUsageFlagBits::TRANSFER_DST_BIT,
			)?;
			let state_buf =
				handle.allocate_mesh_buffer(32, vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT)?;
			let mut init_state = [0u8; 32];
			init_state[0..4].copy_from_slice(&1.0_f32.to_le_bytes());
			init_state[12..16].copy_from_slice(&1.0_f32.to_le_bytes());
			init_state[16..20].copy_from_slice(&1.0_f32.to_le_bytes());
			state_buf.write_and_flush(&init_state)?;
			let adapt_set = ed.write_adapt(hist_buf.raw(), state_buf.raw())?;
			(
				Some(ed),
				Some(hp),
				Some(ap),
				adapt_set,
				Some(hist_buf),
				Some(state_buf),
			)
		} else {
			(None, None, None, vk::DescriptorSet::default(), None, None)
		};
		// Zeroed fallback bound to `env_sh` when no convolved dome is active —
		// the `env_ibl` flag gates reads, but the descriptor must stay valid.
		let env_sh_zero = mesh_enabled
			.then(|| -> Result<MeshBuffer> {
				let buf = handle.allocate_mesh_buffer(
					crate::runtime::ENV_SH_RESULT_SIZE as usize,
					vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT,
				)?;
				buf.write_and_flush(&[0u8; 144])?;
				Ok(buf)
			})
			.transpose()?;

		let mut slots = Vec::with_capacity(config.target_slot_count as usize);
		for slot_index in 0..config.target_slot_count {
			let graphics = if mesh_enabled {
				let target = handle.allocate_render_target_with_readback(
					config.width,
					config.height,
					color_readback,
				)?;
				let scene_uniform = handle.allocate_mesh_buffer(
					SCENE_LIGHTS_SIZE,
					vk::BufferUsageFlagBits::UNIFORM_BUFFER_BIT,
				)?;
				let exposure_raw = exposure_state_buf
					.as_ref()
					.expect("exposure state buffer allocated")
					.raw();
				let white_view = white_texture
					.as_ref()
					.and_then(|t| t.native())
					.map(|n| n.view())
					.expect("white fallback texture allocated");
				let post_set = post_descriptors
					.as_ref()
					.ok_or_else(|| Error::failed_precondition("post descriptor arena unavailable"))?
					.write_scene_post_images(
						slot_index as usize,
						target.hdr_sample_view,
						target.depth_view,
						target.selection.view,
						[target.selection.view, target.selection.view],
						target.depth_view,
						exposure_raw,
						[white_view; 6],
						target.color_supports_storage.then_some(target.color_view),
					)?;
				Some(GraphicsSlot {
					target,
					vertex_buf: None,
					index_buf: None,
					node_buf: None,
					instance_buf: None,
					nodes_fingerprint: None,
					deformed_vertex_buf: None,
					skin_palette_buf: None,
					deformed_base_fp: None,
					skin_palette_fp: None,
					scene_uniform,
					post_set,
					material_ssbo: None,
					cull_params_buf: None,
					cull_inputs_buf: None,
					cull_inputs_fp: None,
					indirect_cmds_buf: None,
					indirect_counts_buf: None,
					occluded_buf: None,
					hiz_written_image: None,
					overlay_instance_buf: None,
					overlay_line_buf: None,
					clustered_lights_buf: None,
					cluster_grid_buf: None,
					cluster_indices_buf: None,
				})
			} else {
				None
			};
			slots.push(Slot {
				generation: 0,
				state: SlotState::Free,
				meter_valid: false,
				graphics,
				sampled_images: SmallVec::new(),
				env_prefiltered: None,
				scene_mesh: None,
				texture_lease: None,
			});
		}
		Ok(Self {
			runtime,
			config,
			max_shadow_extent: if mesh_enabled {
				handle.max_scene_shadow_extent().unwrap_or(0)
			} else {
				0
			},
			state: Rc::new(RefCell::new(RendererState {
				pipeline,
				flat_color_pipeline,
				unlit_pipeline,
				unlit_descriptors,
				_unlit_layouts: unlit_layouts,
				surface_pipeline,
				surface_wire_pipeline,
				scene_multisample,
				surface_blend_pipeline,
				surface_cull_pipeline,
				surface_mrt_pipelines,
				z_prepass_pipelines: HashMap::new(),
				scene_transparency: None,
				scene_shadow_pipeline,
				scene_shadow_opaque_pipeline,
				scene_dof_depth_pipeline: None,
				selection_mask_pipeline,
				selection_mask_wire_pipeline,
				scene_pick_pipeline: None,
				scene_pick_wire_pipeline: None,
				scene_overlay_mesh_pipeline: None,
				scene_overlay_line_pipeline: None,
				overlay_mesh_vb: None,
				overlay_mesh_ib: None,
				overlay_mesh_layout: (0, 0, 0, 0),
				scene_gbuffer_pipeline,
				gi_cache: None,
				gi_bvh_cache: None,
				canvas_grid_pipeline,
				scene_grid_pipeline,
				scene_post_pipeline,
				scene_post_comp_pipeline,
				post_descriptors,
				_post_layouts: post_layouts,
				surface_descriptors,
				transform_descriptors,
				transform_pipeline,
				skinning_descriptors,
				skinning_pipeline,
				hiz_descriptors,
				hiz_pipeline,
				cull_descriptors,
				cull_pipeline,
				light_grid_descriptors,
				light_grid_pipeline,
				exposure_descriptors,
				exposure_hist_pipeline,
				exposure_adapt_pipeline,
				exposure_adapt_set,
				exposure_hist_buf,
				exposure_state_buf,
				exposure_hist_initialized: false,
				exposure_gpu_active: Cell::new(false),
				post_compute_descriptors,
				post_compute_pipelines,
				temporal_descriptors,
				temporal_pipeline,
				temporal_history: None,
				taa_descriptors,
				taa_pipeline,
				taa_history: None,
				scene_velocity_pipeline,
				motion_history: MotionHistoryState::default(),
				supports_indirect_cull,
				_surface_layouts: surface_layouts,
				textures: HashMap::new(),
				white_texture,
				dummy_depth,
				env_brdf_lut: None,
				prefiltered_dome: None,
				env_sh_zero,
				slots,
				retired_targets: Vec::new(),
				building: None,
				resolved_exposure: Cell::new(1.0),
				frame_mean_luminance: Cell::new(0.0),
				frame_dome_fill: Cell::new(0.0),
				meter_dome_fill: Cell::new(0.0),
				exposure_scene_fp: Cell::new(0),
				color_readback,
				pick_buffer_enabled: Cell::new(false),
				backface_culling: Cell::new(true),
				closed: false,
			})),
		})
	}

	/// Lazily bake the split-sum BRDF LUT once and convolve `dome` when its
	/// `Rc` identity changed — each environment rebake swaps the dome `Rc`,
	/// so a pointer key re-convolves exactly once per bake.
	pub(crate) fn ensure_env_ibl(
		&self,
		dome: &Rc<NativeRgbaImage>,
	) -> Result<(Rc<NativeRgbaImage>, Rc<crate::runtime::PrefilteredDome>)> {
		let handle = self.runtime.handle();
		let lut = {
			let mut state = self.state.borrow_mut();
			match state.env_brdf_lut.as_ref() {
				Some(lut) => lut.clone(),
				None => {
					let lut = handle.bake_env_brdf_lut()?;
					state.env_brdf_lut = Some(lut.clone());
					lut
				}
			}
		};
		if let Some((cached, convolved)) = self.state.borrow().prefiltered_dome.as_ref()
			&& cached.upgrade().is_some_and(|live| Rc::ptr_eq(&live, dome))
		{
			return Ok((lut, convolved.clone()));
		}
		let convolved = handle.convolve_environment_dome(dome)?;
		self.state.borrow_mut().prefiltered_dome = Some((Rc::downgrade(dome), convolved.clone()));
		Ok((lut, convolved))
	}

	/// Resize the render targets in place without rebuilding Vulkan pipelines,
	/// descriptor arenas, registered textures, or cached World GI probes.
	pub fn resize(&mut self, width: u32, height: u32) -> Result<()> {
		if width == 0 || height == 0 {
			return Err(Error::invalid_argument(
				"render::Renderer resize requires non-zero width and height",
			));
		}
		if self.config.width == width && self.config.height == height {
			return Ok(());
		}
		let events = {
			let state = self.state.borrow();
			if state.closed {
				return Err(Error::failed_precondition("render::Renderer is closed"));
			}
			if state.building.is_some() {
				return Err(Error::failed_precondition(
					"render::Renderer cannot resize with a frame in progress",
				));
			}
			state
				.slots
				.iter()
				.filter_map(|slot| match &slot.state {
					SlotState::Submitted(event) => Some(event.clone()),
					_ => None,
				})
				.collect::<Vec<_>>()
		};
		for event in events {
			event.wait()?;
		}
		let handle = self.runtime.handle();
		let mut state = self.state.borrow_mut();
		let color_readback = state.color_readback;
		let RendererState {
			slots,
			retired_targets,
			post_descriptors,
			exposure_state_buf,
			exposure_gpu_active,
			frame_mean_luminance,
			white_texture,
			..
		} = &mut *state;
		retired_targets.retain(|(lease, _)| lease.strong_count() > 0);
		let post_descriptors = post_descriptors.as_ref();
		let exposure_raw = exposure_state_buf
			.as_ref()
			.map(MeshBuffer::raw)
			.unwrap_or_default();
		let white_view = white_texture
			.as_ref()
			.and_then(|t| t.native())
			.map(|n| n.view());
		let mut new_targets = Vec::with_capacity(slots.len());
		for slot in slots.iter() {
			if slot.graphics.is_some() {
				new_targets.push(Some(handle.allocate_render_target_with_readback(
					width,
					height,
					color_readback,
				)?));
			} else {
				new_targets.push(None);
			}
		}
		for (slot_index, (slot, target)) in slots.iter_mut().zip(new_targets).enumerate() {
			slot.state = SlotState::Free;
			slot.meter_valid = false;
			slot.sampled_images.clear();
			slot.env_prefiltered = None;
			slot.scene_mesh = None;
			let active_lease = slot
				.texture_lease
				.take()
				.filter(|lease| lease.strong_count() > 0);
			if let (Some(gfx), Some(target)) = (slot.graphics.as_mut(), target) {
				let post_set = post_descriptors
					.ok_or_else(|| Error::failed_precondition("post descriptor arena unavailable"))?
					.write_scene_post_images(
						slot_index,
						target.hdr_sample_view,
						target.depth_view,
						target.selection.view,
						[target.selection.view, target.selection.view],
						target.depth_view,
						exposure_raw,
						[white_view.expect("white fallback view"); 6],
						target.color_supports_storage.then_some(target.color_view),
					)?;
				let old_target = std::mem::replace(&mut gfx.target, target);
				if let Some(lease) = active_lease {
					retired_targets.push((lease, old_target));
				}
				gfx.post_set = post_set;
				gfx.hiz_written_image = None;
			}
		}
		frame_mean_luminance.set(0.0);
		exposure_gpu_active.set(false);
		self.config.width = width;
		self.config.height = height;
		Ok(())
	}

	/// Return this session's fixed configuration.
	pub fn config(&self) -> &RendererConfig {
		&self.config
	}

	/// The pre-tonemap exposure multiplier applied by the last `begin_*`
	/// scene call — the metered auto-exposure factor, or the fixed manual
	/// `ScenePostConfig::exposure` when metering is off. `1.0` before the
	/// first frame; read back by viewports to display the live exposure.
	pub fn resolved_exposure(&self) -> f32 {
		self.state.borrow().resolved_exposure.get()
	}

	/// Return whether the graphics draw paths are available.
	pub fn has_mesh_path(&self) -> bool {
		self.state.borrow().pipeline.is_some()
	}

	/// MSAA sample counts the surface path supports on this device, in
	/// ascending order. Empty when the device supports no multisampling.
	pub fn supported_msaa_samples(&self) -> Vec<u32> {
		self
			.state
			.borrow()
			.scene_multisample
			.as_ref()
			.map(|msaa| msaa.counts().map(|count| count.as_raw()).collect())
			.unwrap_or_default()
	}

	#[cfg(feature = "viewer")]
	pub(crate) fn supported_shadow_map_resolutions(&self) -> Vec<ShadowMapResolution> {
		[
			ShadowMapResolution::K1,
			ShadowMapResolution::K2,
			ShadowMapResolution::K4,
		]
		.into_iter()
		.filter(|resolution| {
			SceneShadowLayout {
				tile_size: resolution.tile_size(),
				count: SCENE_SHADOW_CASCADES,
			}
			.extent()
				<= self.max_shadow_extent
		})
		.collect()
	}

	/// Associate a semantic material texture handle with one native Texture.
	///
	/// Replacing an existing handle affects future frames only. Submitted frames
	/// retain the exact native image they referenced until their producer event
	/// completes.
	pub fn register_texture(&self, handle: TextureHandle, texture: &Texture) -> Result<()> {
		if handle.0 == 0 {
			return Err(Error::invalid_argument(
				"render::Renderer texture handles must be non-zero",
			));
		}
		if !texture.runtime().same_as(&self.runtime.handle()) {
			return Err(Error::invalid_argument(
				"render::Renderer registered Texture belongs to a different Runtime",
			));
		}
		if texture.native().is_none() {
			return Err(Error::failed_precondition(
				"render::Renderer sampled textures require native image backing",
			));
		}
		let mut state = self.state.borrow_mut();
		if state.closed {
			return Err(Error::failed_precondition("render::Renderer is closed"));
		}
		state.textures.insert(handle, texture.clone());
		Ok(())
	}

	// ── Frame sources ─────────────────────────────────────────────────────────

	/// Begin one frame from a completed packed source `Texture` (blit path).
	pub fn begin_frame(&self, source: &Texture) -> Result<()> {
		if !source.runtime().same_as(&self.runtime.handle()) {
			return Err(Error::invalid_argument(
				"render::Renderer source Texture belongs to a different Runtime",
			));
		}
		if source.width() != self.config.width as usize
			|| source.height() != self.config.height as usize
		{
			return Err(Error::invalid_argument(format!(
				"render::Renderer source extent {}x{} does not match configured {}x{}",
				source.width(),
				source.height(),
				self.config.width,
				self.config.height,
			)));
		}
		let (slot, generation) = self.acquire_free_slot()?;
		match blit(source) {
			Ok(texture) => {
				self.state.borrow_mut().building = Some(Building {
					slot,
					generation,
					source: BuildingSource::Texture(texture),
				});
				Ok(())
			}
			Err(error) => {
				self.release_slot(slot, generation);
				Err(error)
			}
		}
	}

	/// Begin one frame using the vertex-color-lit pipeline.
	///
	/// Requires `has_mesh_path()`.
	pub fn begin_frame_mesh(&self, mesh: &MeshData, camera: &Camera) -> Result<()> {
		self.require_graphics("mesh")?;
		camera.validate()?;
		self.validate_mesh_capacity(mesh)?;
		let (slot_idx, generation) = self.acquire_free_slot()?;
		let vp = camera.get_view_projection_matrix();
		let push_data = build_vcl_push(&vp, self.config.light_direction, self.config.ambient);
		let index_count = u32::try_from(mesh.indices.len())
			.map_err(|_| Error::out_of_range("mesh index count overflows u32"))?;
		if let Err(e) = self.write_mesh_to_slot(slot_idx, mesh) {
			self.release_slot(slot_idx, generation);
			return Err(e);
		}
		self.state.borrow_mut().building = Some(Building {
			slot: slot_idx,
			generation,
			source: BuildingSource::Mesh {
				index_count,
				push_data,
			},
		});
		Ok(())
	}

	/// Begin one frame using the flat-color material pipeline.
	///
	/// Requires `has_mesh_path()`. `material` parameters are baked into the
	/// push constant block at record time — no GPU buffer is retained.
	pub fn begin_frame_flat_color(
		&self,
		mesh: &MeshData,
		camera: &Camera,
		material: &FlatColorMaterial,
	) -> Result<()> {
		self.require_graphics("flat_color")?;
		material.validate()?;
		camera.validate()?;
		self.validate_mesh_capacity(mesh)?;
		let (slot_idx, generation) = self.acquire_free_slot()?;
		let mvp = camera.get_view_projection_matrix();
		let push_data = build_flat_color_push(&mvp, material);
		let index_count = u32::try_from(mesh.indices.len())
			.map_err(|_| Error::out_of_range("mesh index count overflows u32"))?;
		if let Err(e) = self.write_mesh_to_slot(slot_idx, mesh) {
			self.release_slot(slot_idx, generation);
			return Err(e);
		}
		self.state.borrow_mut().building = Some(Building {
			slot: slot_idx,
			generation,
			source: BuildingSource::FlatColor {
				index_count,
				push_data,
			},
		});
		Ok(())
	}

	/// Begin one frame drawing the procedural canvas grid.
	///
	/// Requires `has_mesh_path()`. The draw is a vertexless fullscreen
	/// triangle; `frame` is baked into the 100-byte fragment push block and
	/// the scissor limits coverage to `frame`'s destination rect.
	pub fn begin_frame_canvas_grid(&self, frame: &CanvasGridFrame) -> Result<()> {
		self.require_graphics("canvas_grid")?;
		frame.validate()?;
		if frame.dst_x < 0
			|| frame.dst_y < 0
			|| frame.dst_x as u64 + u64::from(frame.dst_w) > u64::from(self.config.width)
			|| frame.dst_y as u64 + u64::from(frame.dst_h) > u64::from(self.config.height)
		{
			return Err(Error::out_of_range(
				"canvas-grid destination rect must lie inside the render target",
			));
		}
		let (slot_idx, generation) = self.acquire_free_slot()?;
		self.state.borrow_mut().building = Some(Building {
			slot: slot_idx,
			generation,
			source: BuildingSource::CanvasGrid {
				push_data: frame.pack_push(),
			},
		});
		Ok(())
	}

	/// Begin one frame using the unlit textured material pipeline.
	///
	/// Requires `has_mesh_path()`. Material tint and UV transform are baked
	/// into the push block. `base_color_texture` resolves through
	/// [`Renderer::register_texture`]; `None` uses the renderer's retained white
	/// texture so tint-only unlit materials remain a valid draw path.
	pub fn begin_frame_unlit(
		&self,
		mesh: &MeshData,
		camera: &Camera,
		material: &UnlitMaterial,
	) -> Result<()> {
		self.require_graphics("unlit")?;
		material.validate()?;
		camera.validate()?;
		self.validate_mesh_capacity(mesh)?;
		let texture = {
			let state = self.state.borrow();
			let texture = if let Some(handle) = material.base_color_texture {
				state.textures.get(&handle).ok_or_else(|| {
					Error::invalid_argument(format!(
						"render::Renderer has no Texture registered for handle {}",
						handle.0
					))
				})?
			} else {
				state
					.white_texture
					.as_ref()
					.ok_or_else(|| Error::failed_precondition("unlit default texture unavailable"))?
			};
			texture
				.native()
				.ok_or_else(|| Error::failed_precondition("unlit Texture is not image-backed"))?
		};
		let (slot_idx, generation) = self.acquire_free_slot()?;
		let mvp = camera.get_view_projection_matrix();
		let push_data = build_unlit_push(&mvp, material);
		let index_count = u32::try_from(mesh.indices.len())
			.map_err(|_| Error::out_of_range("mesh index count overflows u32"))?;
		if let Err(e) = self.write_mesh_to_slot(slot_idx, mesh) {
			self.release_slot(slot_idx, generation);
			return Err(e);
		}
		self.state.borrow_mut().building = Some(Building {
			slot: slot_idx,
			generation,
			source: BuildingSource::Unlit {
				index_count,
				push_data,
				texture,
			},
		});
		Ok(())
	}

	/// Begin one frame by compiling and drawing a semantic `Scene`.
	///
	/// Requires `has_mesh_path()`. The scene is validated and packed for this
	/// frame. Each visible mesh node produces one draw with its own transform;
	/// nodes with different materials bind different material UBOs and sets.
	///
	/// Material dispatch:
	/// - `Material::Surface` → Surface PBR pipeline.
	/// - `None` (no assignment) → `SurfaceMaterial::default()`.
	/// - Non-Surface materials and scenes exceeding `max_materials_per_scene`
	///   are rejected.
	///
	/// # Errors
	///
	/// Returns an error when the graphics path is unavailable, the scene fails
	/// validation or produces an empty mesh, the compiled vertex/index count
	/// exceeds configured capacity, more than `max_materials_per_scene`
	/// distinct materials are referenced, any assigned material is not
	/// `Material::Surface`, or buffer write fails.
	pub fn begin_frame_scene(&self, scene: &Scene, camera: &Camera) -> Result<()> {
		self.begin_scene(scene, camera, None, None, ScenePreview::default())
	}

	/// Begin one frame by compiling and drawing a semantic `Scene` with optional
	/// post-processing, Tier 3 world-space GI, and SSR settings.
	pub fn begin_frame_scene_with_post(
		&self,
		scene: &Scene,
		camera: &Camera,
		post: Option<&ScenePostConfig>,
	) -> Result<()> {
		self.begin_scene(
			scene,
			camera,
			None,
			None,
			ScenePreview {
				post,
				..Default::default()
			},
		)
	}

	/// Begin an indexed GLB frame in opaque base-color inspection mode.
	///
	/// Uses the camera and existing color/depth targets. Embedded sRGB texels
	/// are filtered in linear space before the base-color factor and display
	/// transfer. The frame retains the sampled images through exact completion.
	///
	/// # Errors
	///
	/// Returns an error for a different Runtime, unavailable graphics, an
	/// invalid camera, exceeded renderer capacity, or an unavailable target slot.
	pub fn begin_frame_glb(
		&self,
		asset: &SceneModel,
		camera: &Camera,
		grid: Option<&SceneGridConfig>,
	) -> Result<()> {
		self.begin_frame_glb_with_mode(asset, camera, SceneDisplayMode::BaseColor, grid, None)
	}

	/// Begin a static GLB frame using the selected viewport shading.
	///
	/// The asset retains mesh-local vertex and index data independently of
	/// camera and rigid node transforms. Wireframe needs twice the canonical
	/// triangle index capacity.
	///
	/// # Errors
	/// Returns an error for a different Runtime, unavailable graphics, an
	/// invalid camera, exceeded capacity, or an unavailable target slot.
	pub fn begin_frame_glb_with_mode(
		&self,
		asset: &SceneModel,
		camera: &Camera,
		mode: SceneDisplayMode,
		grid: Option<&SceneGridConfig>,
		post: Option<&ScenePostConfig>,
	) -> Result<()> {
		self.begin_glb_scene(
			asset,
			camera,
			mode,
			grid,
			ScenePreview {
				post,
				..Default::default()
			},
		)
	}

	/// Enable or disable the per-frame GPU `R32_UINT` Node-ID pick buffer for
	/// O(1) viewport hover/click picking and O(rect) marquee box selection.
	pub fn set_pick_buffer_enabled(&self, enabled: bool) {
		self.state.borrow().pick_buffer_enabled.set(enabled);
	}

	/// Enable or disable hardware backface culling for single-sided opaque
	/// draws (Maya-style viewport shading override). Blend, wireframe, and
	/// double-sided draws are unaffected. Enabled by default.
	pub fn set_backface_culling(&self, enabled: bool) {
		self.state.borrow().backface_culling.set(enabled);
	}

	#[cfg(all(feature = "viewer", test))]
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn begin_model_viewport(
		&self,
		asset: &SceneModel,
		camera: &Camera,
		mode: SceneDisplayMode,
		grid: Option<&SceneGridConfig>,
		post: &ScenePostConfig,
		studio: StudioLighting,
		selection: SceneSelectionHighlight<'_>,
	) -> Result<()> {
		self.begin_model_viewport_with_overlay(asset, camera, mode, grid, post, studio, selection, None)
	}

	#[cfg(feature = "viewer")]
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn begin_model_viewport_with_overlay(
		&self,
		asset: &SceneModel,
		camera: &Camera,
		mode: SceneDisplayMode,
		grid: Option<&SceneGridConfig>,
		post: &ScenePostConfig,
		studio: StudioLighting,
		selection: SceneSelectionHighlight<'_>,
		overlay: Option<SceneOverlayPayload>,
	) -> Result<()> {
		let lit = mode.is_lit();
		let post_fx = post.enabled && lit;
		let post = ScenePostConfig {
			// The viewport exposes tone mapping and exposure independently of PF.
			enabled: lit && (post_fx || post.tone_mapping || post.exposure_auto || post.exposure != 0.0),
			vignette: if post_fx { post.vignette } else { 0.0 },
			chromatic_aberration: if post_fx {
				post.chromatic_aberration
			} else {
				0.0
			},
			bloom: if post_fx { post.bloom } else { 0.0 },
			sun_flare: post_fx && post.sun_flare,
			ambient_occlusion: post.ambient_occlusion && lit,
			indirect_lighting: post.indirect_lighting && lit,
			world_gi: post.world_gi && mode.is_pbr(),
			ssr: post.ssr && mode == SceneDisplayMode::Rendered,
			..*post
		};
		self.begin_glb_scene(
			asset,
			camera,
			mode,
			grid,
			ScenePreview {
				post: Some(&post),
				studio,
				composite_over_canvas: true,
				selection,
				overlay,
			},
		)
	}

	pub(crate) fn begin_glb_scene(
		&self,
		asset: &SceneModel,
		camera: &Camera,
		mode: SceneDisplayMode,
		grid: Option<&SceneGridConfig>,
		preview: ScenePreview<'_>,
	) -> Result<()> {
		if !asset.runtime.same_as(&self.runtime.handle()) {
			return Err(Error::invalid_argument(
				"GLB scene belongs to a different Runtime",
			));
		}
		self.begin_scene(asset.scene(), camera, Some((asset, mode)), grid, preview)
	}
}
