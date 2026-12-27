use super::*;

use smallvec::SmallVec;
use std::{collections::HashMap, rc::Rc, sync::Arc};

use crate::{
	Error, Result,
	render::material::TextureHandle,
	runtime::{
		BINDLESS_TEXTURE_CAPACITY, CLUSTER_GRID_BYTES, CLUSTER_INDICES_BYTES, ComputePipeline,
		GraphicsPipeline, MaterialMipFilter, OVERLAY_INSTANCE_STRIDE, OVERLAY_VERTEX_STRIDE,
		ObservedRoute, RenderComputeAdmission, SCENE_CULL_PARAMS_STRIDE, SCENE_CULL_WORKGROUP,
		SCENE_SKINNING_WORKGROUP, SCENE_TRANSFORM_WORKGROUP, SURFACE_INSTANCE_STRIDE, SceneBloomStep,
		SceneCullPass, SceneDrawCmd, SceneExposurePass, SceneGridDraw, SceneHdrMipsPass,
		SceneHizMipStep, SceneHizPass, SceneIndirectBucket, SceneLightGridPass, SceneOverlayDraw,
		ScenePostComputePass, ScenePostDraw, SceneSelectionMaskDraw, SceneShadowDraw,
		SceneSkinningDispatch, SceneTemporalPass, SceneTransformDispatch,
	},
	vlm::Mat4,
};

use super::super::{
	Texture,
	texture::{RenderTargetLease, texture_from_render_target},
};

impl<'runtime> Renderer<'runtime> {
	pub fn submit_frame(&self) -> Result<RenderFrame> {
		let _qos_frame = crate::runtime::scheduler::TaskScheduler::shared().enter_frame_deadline();
		let building = self
			.state
			.borrow_mut()
			.building
			.take()
			.ok_or_else(|| Error::failed_precondition("render::Renderer has no frame in progress"))?;

		match building.source {
			BuildingSource::Texture(texture) => {
				let producer = match self.runtime.checkpoint() {
					Ok(event) => event,
					Err(error) => {
						self.release_slot(building.slot, building.generation);
						return Err(error);
					}
				};
				let mut state = self.state.borrow_mut();
				let slot = &mut state.slots[building.slot];
				if slot.generation != building.generation || !matches!(slot.state, SlotState::Building) {
					return Err(Error::failed_precondition(
						"render::Renderer frame lease was invalidated",
					));
				}
				slot.state = SlotState::Submitted(producer.clone());
				Ok(RenderFrame {
					slot: building.slot,
					generation: building.generation,
					texture,
					producer,
					is_graphics: false,
					has_gpu_overlay: false,
					state: Rc::downgrade(&self.state),
					released: false,
				})
			}

			// ── Surface — multi-draw scene path ─────────────────────
			BuildingSource::Surface {
				scene_data,
				materials,
				draws,
				wireframe,
				grid,
				post,
				msaa_samples,
				peel_transparency,
				shadow_layout,
				ssr_enabled,
				dof_enabled,
				hdr_mips,
				meter_copy,
				environment,
				env_ibl,
				gi_atlas,
				transform,
				pending_nodes_fp,
				skinning,
				use_deformed_vertices,
				pending_deformed_base_fp,
				pending_skin_palette_fp,
				clear,
				cull_camera,
				exposure_params,
				post_compute_params,
				taa_params,
				motion_extents,
				overlay,
				light_grid,
			} => {
				let (mvp, unjittered_vp, frustum) = *cull_camera;
				let handle = self.runtime.handle();
				let mut sampled_images = SmallVec::new();
				let submitted = (|| {
					let mut state = self.state.borrow_mut();
					if peel_transparency && state.scene_transparency.is_none() {
						let layouts = state
							._surface_layouts
							.as_ref()
							.expect("surface descriptor layouts");
						state.scene_transparency =
							Some(handle.create_scene_transparency(layouts, self.config.target_slot_count)?);
					}
					let msaa = match (state.scene_multisample.as_ref(), msaa_samples) {
						(Some(multisample), Some(samples)) => Some((
							samples,
							multisample.depth_resolve,
							multisample.pipelines_for(&handle, samples)?,
						)),
						_ => None,
					};
					let surface = msaa
						.as_ref()
						.map(|(_, _, pipelines)| &pipelines[2])
						.or(state.surface_pipeline.as_ref())
						.ok_or_else(|| Error::failed_precondition("surface pipeline unavailable"))?;
					let pl = surface.layout();
					let p = if wireframe {
						msaa
							.as_ref()
							.map(|(_, _, pipelines)| &pipelines[0])
							.or(state.surface_wire_pipeline.as_ref())
							.ok_or_else(|| Error::failed_precondition("wireframe pipeline unavailable"))?
							.raw()
					} else {
						surface.raw()
					};
					let blend_p = msaa
						.as_ref()
						.map(|(_, _, pipelines)| &pipelines[1])
						.or(state.surface_blend_pipeline.as_ref())
						.ok_or_else(|| Error::failed_precondition("surface blend pipeline unavailable"))?
						.raw();
					let cull_p = msaa
						.as_ref()
						.map(|(_, _, pipelines)| &pipelines[3])
						.or(state.surface_cull_pipeline.as_ref())
						.ok_or_else(|| Error::failed_precondition("surface cull pipeline unavailable"))?
						.raw();
					let multisample = msaa
						.as_ref()
						.map(|(samples, depth_resolve, _)| (*samples, *depth_resolve));
					// Write scene UBO and build per-draw SceneDrawCmds.
					let slot_ref = &mut state.slots[building.slot];
					let gfx = slot_ref
						.graphics
						.as_mut()
						.ok_or_else(|| Error::failed_precondition("surface graphics slot missing"))?;
					gfx.scene_uniform.write_and_flush(scene_data.as_ref())?;
					let scene_raw = gfx.scene_uniform.raw();
					let refraction_view = draws
						.iter()
						.any(|draw| draw.refracts)
						.then(|| gfx.target.ensure_refraction_image())
						.transpose()?;
					let refraction_depth = draws
						.iter()
						.any(|draw| draw.uses_volume_depth)
						.then(|| gfx.target.ensure_refraction_depth())
						.transpose()?;
					let shadow_view = shadow_layout
						.map(|layout| gfx.target.ensure_shadow_map(layout.extent()))
						.transpose()?;
					let gbuffer_views = ssr_enabled
						.then(|| gfx.target.ensure_gbuffer())
						.transpose()?;
					let has_visible_blend_tris = draws
						.iter()
						.any(|draw| draw.is_blend && draw.camera_visible && draw.index_count >= 3);
					let dof_reuse_peel_depth =
						dof_enabled && peel_transparency && multisample.is_none() && has_visible_blend_tris;
					let dof_depth_view = if dof_reuse_peel_depth {
						Some(gfx.target.ensure_peel_layer0_view()?)
					} else {
						(dof_enabled && draws.iter().any(|draw| draw.is_blend))
							.then(|| gfx.target.ensure_dof_depth())
							.transpose()?
					};
					// Resolve the white-texture and depth fallback views.
					let white_view = state
						.white_texture
						.as_ref()
						.and_then(|t| t.native())
						.map(|n| n.view())
						.ok_or_else(|| {
							Error::failed_precondition("surface white fallback texture unavailable")
						})?;
					let dummy_depth_view = state
						.dummy_depth
						.as_ref()
						.map(|attachment| attachment.view)
						.ok_or_else(|| {
							Error::failed_precondition("surface depth fallback texture unavailable")
						})?;
					let (post_fx_views, temporal_prep, retained_old_temporal) = prepare_temporal_post_views(
						&handle,
						&mut state,
						building.slot,
						&post_compute_params,
						&unjittered_vp,
						white_view,
					)?;
					let (velocity_pass, velocity_view, motion_prep, retained_old_motion) =
						prepare_velocity_pass(
							&handle,
							&mut state,
							building.slot,
							wireframe,
							multisample.is_some(),
							taa_params.is_some() || temporal_prep.is_some(),
							use_deformed_vertices,
							motion_extents,
							pending_nodes_fp,
							pending_deformed_base_fp,
							pending_skin_palette_fp,
							&mvp,
						)?;
					let (taa_pass, taa_prep, retained_old_taa) = prepare_taa_pass(
						&handle,
						&mut state,
						building.slot,
						taa_params,
						&post_compute_params,
						&unjittered_vp,
						velocity_view,
						white_view,
					)?;
					let resolve_out_view = {
						let gfx_r = state.slots[building.slot]
							.graphics
							.as_ref()
							.expect("graphics slot populated");
						if let Some(ref taa) = taa_pass {
							Some(taa.staging_view)
						} else if gfx_r.target.color_supports_storage {
							Some(gfx_r.target.color_view)
						} else {
							None
						}
					};
					{
						let gfx_r = state.slots[building.slot]
							.graphics
							.as_ref()
							.expect("graphics slot populated");
						let hdr_sample_view = gfx_r.target.hdr_sample_view;
						let depth_view = gfx_r.target.depth_view;
						let selection_view = gfx_r.target.selection.view;
						let gb_views = gbuffer_views.unwrap_or([selection_view, selection_view]);
						let trans_depth_view = dof_depth_view.unwrap_or(depth_view);
						let exposure_raw = state
							.exposure_state_buf
							.as_ref()
							.ok_or_else(|| Error::failed_precondition("exposure state buffer unavailable"))?
							.raw();
						let post_set = state
							.post_descriptors
							.as_ref()
							.ok_or_else(|| Error::failed_precondition("post descriptor arena unavailable"))?
							.write_scene_post_images(
								building.slot,
								hdr_sample_view,
								depth_view,
								selection_view,
								gb_views,
								trans_depth_view,
								exposure_raw,
								post_fx_views,
								resolve_out_view,
							)?;
						state.slots[building.slot]
							.graphics
							.as_mut()
							.expect("graphics slot populated")
							.post_set = post_set;
					}
					// Write scene descriptor set.
					let sh_zero = state
						.env_sh_zero
						.as_ref()
						.ok_or_else(|| Error::failed_precondition("env SH fallback buffer unavailable"))?
						.raw();
					let scene_set = state
						.surface_descriptors
						.as_ref()
						.ok_or_else(|| Error::failed_precondition("surface descriptor arena unavailable"))?
						.write_scene_slot(
							building.slot,
							scene_raw,
							SCENE_LIGHTS_SIZE as u64,
							environment
								.as_ref()
								.map_or(white_view, |image| image.view()),
							shadow_view.unwrap_or(dummy_depth_view),
							[
								refraction_view.unwrap_or(white_view),
								refraction_depth.unwrap_or(dummy_depth_view),
							],
							gi_atlas.as_ref().map_or(white_view, |image| image.view()),
							[
								env_ibl.as_ref().map_or(white_view, |(_, p)| p.sample_view),
								env_ibl.as_ref().map_or(white_view, |(lut, _)| lut.view()),
							],
							env_ibl.as_ref().map_or(sh_zero, |(_, p)| p.sh_buffer),
							env_ibl.as_ref().map_or(0, |(_, p)| p.sh_result_offset),
						)?;
					let has_world_gi = gi_atlas.is_some();
					sampled_images.extend(environment);
					sampled_images.extend(gi_atlas);
					sampled_images.extend(env_ibl.as_ref().map(|(lut, _)| lut.clone()));
					state.slots[building.slot].env_prefiltered = env_ibl.as_ref().map(|(_, p)| p.clone());
					// Pack all scene materials into one flat MaterialParams[] SSBO and
					// deduplicate their sampled textures into the set-0 bindless table.
					let mut bindless_textures: Vec<(vk::ImageView, MaterialMipFilter)> =
						vec![(white_view, MaterialMipFilter::Base)];
					let mut bindless_lookup: HashMap<(u64, u8), u32> = HashMap::new();
					bindless_lookup.insert((white_view.as_raw(), MaterialMipFilter::Base as u8), 0);
					let mut material_ssbo_bytes = vec![0u8; materials.len().max(1) * MATERIAL_PARAMS_SIZE];
					for (mat_index, mat) in materials.iter().enumerate() {
						let base = mat_index * MATERIAL_PARAMS_SIZE;
						material_ssbo_bytes[base..base + MATERIAL_PARAMS_SIZE]
							.copy_from_slice(&mat.material_data);
						let registered = |handle: Option<TextureHandle>| {
							handle
								.and_then(|h| state.textures.get(&h))
								.and_then(Texture::native)
						};
						for slot_i in 0..mat.images.len() {
							let image = mat.images.get(slot_i).cloned().flatten().or_else(|| {
								let handle = if slot_i >= 10 {
									// Graph image-node inputs → reserved graph texture slots.
									mat
										.shader
										.as_ref()
										.and_then(|shader| shader.textures.get(slot_i - 10).copied().flatten())
										.map(|tex| tex.handle)
								} else {
									mat.textures.get(slot_i).copied().flatten()
								};
								handle.and_then(|id| registered(Some(id)))
							});
							let tex_idx = if let Some(img) = image {
								let view = img.view();
								let filter = mat
									.mip_filters
									.get(slot_i)
									.copied()
									.unwrap_or(MaterialMipFilter::Base);
								sampled_images.push(img);
								let key = (view.as_raw(), filter as u8);
								if let Some(&existing) = bindless_lookup.get(&key) {
									existing
								} else {
									let next_idx = u32::try_from(bindless_textures.len())
										.map_err(|_| Error::resource_exhausted("bindless texture table overflow"))?;
									if next_idx >= BINDLESS_TEXTURE_CAPACITY {
										return Err(Error::resource_exhausted(
											"scene unique material texture count exceeds bindless table capacity",
										));
									}
									bindless_textures.push((view, filter));
									bindless_lookup.insert(key, next_idx);
									next_idx
								}
							} else {
								0
							};
							let off = base + MATERIAL_TEX_IDX_OFF + slot_i * 4;
							material_ssbo_bytes[off..off + 4].copy_from_slice(&tex_idx.to_le_bytes());
						}
					}
					let mat_ssbo_raw = {
						let gfx = state.slots[building.slot]
							.graphics
							.as_mut()
							.ok_or_else(|| {
								Error::failed_precondition("surface graphics slot missing (material)")
							})?;
						write_slot_mesh_buffer(
							&handle,
							&mut gfx.material_ssbo,
							&material_ssbo_bytes,
							vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT,
						)?;
						gfx
							.material_ssbo
							.as_ref()
							.expect("material SSBO allocated")
							.raw()
					};
					state
						.surface_descriptors
						.as_ref()
						.unwrap()
						.write_scene_materials(
							building.slot,
							mat_ssbo_raw,
							material_ssbo_bytes.len() as u64,
							&bindless_textures,
							white_view,
						)?;
					let mut draw_cmds: Vec<SceneDrawCmd> = Vec::with_capacity(draws.len());
					for draw in &draws {
						draw_cmds.push(SceneDrawCmd {
							index_start: draw.index_start,
							index_count: draw.index_count,
							instance: draw.instance,
							push_data: draw.push_data,
							material_index: draw.mat_index as u32,
							is_blend: draw.is_blend,
							refracts: draw.refracts,
							split_transmission_faces: draw.split_transmission_faces,
							camera_visible: draw.camera_visible,
							cull_back: draw.cull_back,
							is_alpha_masked: draw.is_alpha_masked,
						});
					}
					let grid_draw = match grid {
						Some(push_data) => {
							let p = state
								.scene_grid_pipeline
								.as_ref()
								.ok_or_else(|| Error::failed_precondition("scene-grid pipeline unavailable"))?;
							Some(SceneGridDraw {
								pipeline: p.raw(),
								pipeline_layout: p.layout(),
								push_data: *push_data,
							})
						}
						None => None,
					};
					// Record and submit. Zero-hitch OA DNA background specialization:
					// render with the precompiled uber-shader while `oa-jit-compile`
					// specializes `scene_post.frag.slang` for `post_flags`, then swap in
					// the dead-code-eliminated pipeline cleanly at the frame boundary.
					let uber_post = state
						.scene_post_pipeline
						.as_ref()
						.ok_or_else(|| Error::failed_precondition("scene-post pipeline unavailable"))?;
					let post_flags = post
						.get(0..4)
						.and_then(|bytes| bytes.try_into().ok())
						.map(u32::from_le_bytes);
					let (specialized_post, specialized_post_comp, post_compute_resolve) = if resolve_out_view
						.is_some()
						&& let Some(uber_comp) = state.scene_post_comp_pipeline.as_ref()
					{
						let spec_comp = post_flags.and_then(|flags| {
							let post_l = state._post_layouts.as_ref()?;
							let surf_l = state._surface_layouts.as_ref()?;
							handle.jit_admit_scene_post_compute_pipeline(
								flags,
								post_l.sampler_layout,
								surf_l.scene_layout,
							)
						});
						let pair = match spec_comp.as_ref() {
							Some(s) => (s.raw(), s.layout()),
							None => (uber_comp.raw(), uber_comp.layout()),
						};
						(None, spec_comp, Some(pair))
					} else {
						let spec_frag = post_flags.and_then(|flags| {
							let post_l = state._post_layouts.as_ref()?;
							let surf_l = state._surface_layouts.as_ref()?;
							handle.jit_admit_scene_post_pipeline(
								flags,
								post_l.sampler_layout,
								surf_l.scene_layout,
							)
						});
						(spec_frag, None, None)
					};
					let (post_pipeline, post_layout) = match specialized_post.as_ref() {
						Some(specialized) => (specialized.raw(), specialized.layout()),
						None => (uber_post.raw(), uber_post.layout()),
					};
					let shadow = shadow_layout
						.map(|layout| {
							let projections = std::array::from_fn(|i| {
								let offset = SCENE_LIGHTS_SHADOW_VP_OFF + i * 64;
								let mut matrix = [0; 64];
								matrix.copy_from_slice(&scene_data[offset..offset + 64]);
								matrix
							});
							let pipeline = state
								.scene_shadow_pipeline
								.as_ref()
								.ok_or_else(|| Error::failed_precondition("scene shadow pipeline unavailable"))?;
							let opaque = state.scene_shadow_opaque_pipeline.as_ref().ok_or_else(|| {
								Error::failed_precondition("scene shadow opaque pipeline unavailable")
							})?;
							Ok::<_, Error>(SceneShadowDraw {
								pipeline: pipeline.raw(),
								opaque_pipeline: opaque.raw(),
								projections,
								layout,
							})
						})
						.transpose()?;
					let selection_mask_draws: Vec<SceneSelectionMaskDraw> = draws
						.iter()
						.filter(|draw| draw.camera_visible && draw.highlight_bits != 0)
						.map(|draw| {
							let mut push_data = draw.push_data;
							push_data[112..116].copy_from_slice(&draw.highlight_bits.to_le_bytes());
							SceneSelectionMaskDraw {
								index_start: draw.index_start,
								index_count: draw.index_count,
								instance: draw.instance,
								push_data,
							}
						})
						.collect();
					let selection_mask = (!selection_mask_draws.is_empty())
						.then(|| {
							let pipeline = if wireframe {
								state.selection_mask_wire_pipeline.as_ref()
							} else {
								state.selection_mask_pipeline.as_ref()
							}
							.ok_or_else(|| Error::failed_precondition("selection-mask pipeline unavailable"))?;
							Ok::<_, Error>((pipeline.raw(), selection_mask_draws.as_slice()))
						})
						.transpose()?;
					let pick_enabled = state.pick_buffer_enabled.get();
					let pick_draws: Vec<SceneSelectionMaskDraw> = if pick_enabled {
						draws
							.iter()
							.filter(|draw| draw.camera_visible)
							.map(|draw| {
								let mut push_data = draw.push_data;
								let pick_id = draw.instance.saturating_add(1);
								push_data[112..116].copy_from_slice(&pick_id.to_le_bytes());
								SceneSelectionMaskDraw {
									index_start: draw.index_start,
									index_count: draw.index_count,
									instance: draw.instance,
									push_data,
								}
							})
							.collect()
					} else {
						Vec::new()
					};
					let pick_pass = if pick_enabled {
						if state.scene_pick_pipeline.is_none() {
							state.scene_pick_pipeline = Some(handle.create_scene_pick_pipeline(pl, false)?);
						}
						if state.scene_pick_wire_pipeline.is_none() {
							state.scene_pick_wire_pipeline = Some(handle.create_scene_pick_pipeline(pl, true)?);
						}
						let pick_pipe = if wireframe {
							state
								.scene_pick_wire_pipeline
								.as_ref()
								.expect("pick wire pipeline created")
						} else {
							state
								.scene_pick_pipeline
								.as_ref()
								.expect("pick pipeline created")
						}
						.raw();
						state.slots[building.slot]
							.graphics
							.as_mut()
							.expect("graphics slot populated")
							.target
							.ensure_pick()?;
						Some((pick_pipe, pick_draws.as_slice()))
					} else {
						None
					};
					let overlay_draw = if let Some(ov) = overlay.as_deref() {
						if state.scene_overlay_mesh_pipeline.is_none() {
							state.scene_overlay_mesh_pipeline =
								Some(handle.create_scene_overlay_pipeline(false)?);
						}
						if state.scene_overlay_line_pipeline.is_none() {
							state.scene_overlay_line_pipeline = Some(handle.create_scene_overlay_pipeline(true)?);
						}
						if state.overlay_mesh_vb.is_none() || state.overlay_mesh_ib.is_none() {
							let (vb_bytes, ib_bytes, layout) = build_overlay_unit_meshes();
							let vb = handle
								.allocate_mesh_buffer(vb_bytes.len(), vk::BufferUsageFlagBits::VERTEX_BUFFER_BIT)?;
							vb.write_and_flush(&vb_bytes)?;
							let ib = handle
								.allocate_mesh_buffer(ib_bytes.len(), vk::BufferUsageFlagBits::INDEX_BUFFER_BIT)?;
							ib.write_and_flush(&ib_bytes)?;
							state.overlay_mesh_vb = Some(vb);
							state.overlay_mesh_ib = Some(ib);
							state.overlay_mesh_layout = layout;
						}
						let sphere_count = ov.sphere_instances.len() as u32;
						let bone_count = ov.bone_instances.len() as u32;
						let total_instances = (sphere_count + bone_count).max(1) as usize;
						let mut inst_bytes = Vec::with_capacity(total_instances * OVERLAY_INSTANCE_STRIDE);
						for inst in ov.sphere_instances.iter().chain(ov.bone_instances.iter()) {
							for f in inst {
								inst_bytes.extend_from_slice(&f.to_le_bytes());
							}
						}
						if inst_bytes.is_empty() {
							inst_bytes.resize(OVERLAY_INSTANCE_STRIDE, 0);
						}
						let gfx_slot = state.slots[building.slot]
							.graphics
							.as_mut()
							.expect("graphics slot populated");
						write_slot_mesh_buffer(
							&handle,
							&mut gfx_slot.overlay_instance_buf,
							&inst_bytes,
							vk::BufferUsageFlagBits::VERTEX_BUFFER_BIT,
						)?;
						let line_count = ov.line_vertices.len() as u32;
						let line_vb = if line_count > 0 {
							let mut line_bytes =
								Vec::with_capacity(ov.line_vertices.len() * OVERLAY_VERTEX_STRIDE);
							for v in &ov.line_vertices {
								for f in v {
									line_bytes.extend_from_slice(&f.to_le_bytes());
								}
							}
							write_slot_mesh_buffer(
								&handle,
								&mut gfx_slot.overlay_line_buf,
								&line_bytes,
								vk::BufferUsageFlagBits::VERTEX_BUFFER_BIT,
							)?;
							gfx_slot
								.overlay_line_buf
								.as_ref()
								.expect("overlay line buffer populated")
								.raw()
						} else {
							vk::Buffer::default()
						};
						let mut ov_push = [0u8; 96];
						for (row_idx, row) in mvp.m.iter().enumerate() {
							for (col_idx, &val) in row.iter().enumerate() {
								let off = (row_idx * 4 + col_idx) * 4;
								ov_push[off..off + 4].copy_from_slice(&val.to_le_bytes());
							}
						}
						for (i, c) in ov.key_dir.iter().enumerate() {
							ov_push[64 + i * 4..68 + i * 4].copy_from_slice(&c.to_le_bytes());
						}
						ov_push[76..80].copy_from_slice(&ov.edge_width_px.to_le_bytes());
						for (i, c) in ov.fill_dir.iter().enumerate() {
							ov_push[80 + i * 4..84 + i * 4].copy_from_slice(&c.to_le_bytes());
						}
						ov_push[92..96].copy_from_slice(&0.0f32.to_le_bytes());
						let (sphere_idx_cnt, bone_idx_first, bone_idx_cnt, bone_vtx_off) =
							state.overlay_mesh_layout;
						let mesh_pipe = state
							.scene_overlay_mesh_pipeline
							.as_ref()
							.expect("overlay mesh pipeline created");
						let line_pipe = state
							.scene_overlay_line_pipeline
							.as_ref()
							.expect("overlay line pipeline created");
						Some(SceneOverlayDraw {
							xray: ov.xray,
							mesh_pipeline: mesh_pipe.raw(),
							line_pipeline: line_pipe.raw(),
							pipeline_layout: mesh_pipe.layout(),
							push_data: ov_push,
							mesh_vertex_buffer: state
								.overlay_mesh_vb
								.as_ref()
								.expect("overlay mesh vb")
								.raw(),
							mesh_index_buffer: state
								.overlay_mesh_ib
								.as_ref()
								.expect("overlay mesh ib")
								.raw(),
							instance_buffer: state.slots[building.slot]
								.graphics
								.as_ref()
								.expect("graphics slot")
								.overlay_instance_buf
								.as_ref()
								.expect("overlay instance buffer")
								.raw(),
							sphere_index_count: sphere_idx_cnt,
							sphere_instance_count: sphere_count,
							bone_index_first: bone_idx_first,
							bone_index_count: bone_idx_cnt,
							bone_vertex_offset: bone_vtx_off,
							bone_instance_first: sphere_count,
							bone_instance_count: bone_count,
							line_vertex_buffer: line_vb,
							line_vertex_count: line_count,
						})
					} else {
						None
					};
					let has_gpu_overlay = overlay_draw.is_some();
					let gbuffer_pipeline = ssr_enabled
						.then(|| {
							state
								.scene_gbuffer_pipeline
								.as_ref()
								.map(GraphicsPipeline::raw)
								.ok_or_else(|| Error::failed_precondition("scene-gbuffer pipeline unavailable"))
						})
						.transpose()?;
					let mrt_pipelines = (ssr_enabled && multisample.is_none() && !wireframe)
						.then(|| {
							state
								.surface_mrt_pipelines
								.as_ref()
								.map(|[opaque, cull]| (opaque.raw(), cull.raw()))
								.ok_or_else(|| Error::failed_precondition("surface-mrt pipeline unavailable"))
						})
						.transpose()?;
					// Wave 3A: Vertex-only depth prepass (Z-prepass) for dense opaque
					// non-masked scenes so the subsequent PBR pass achieves exact Early-Z
					// rejection with zero fragment overdraw.
					let (opaque_non_masked_draws, opaque_non_masked_tris) = draws
						.iter()
						.filter(|d| !d.is_blend && !d.is_alpha_masked && d.camera_visible)
						.fold((0usize, 0usize), |(dc, tc), d| {
							(dc + 1, tc + (d.index_count as usize / 3))
						});
					let z_prepass =
						if !wireframe && opaque_non_masked_draws >= 8 && opaque_non_masked_tris >= 16_384 {
							let samples = multisample.map_or(vk::SampleCountFlags::_1_BIT, |(s, _)| s);
							let pair = match state.z_prepass_pipelines.entry(samples.as_raw()) {
								std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
								std::collections::hash_map::Entry::Vacant(e) => {
									e.insert(handle.create_scene_z_prepass_pipelines(pl, samples)?)
								}
							};
							Some((pair[0].raw(), pair[1].raw()))
						} else {
							None
						};
					let dof_depth_pipeline = if !dof_reuse_peel_depth && dof_depth_view.is_some() {
						if state.scene_dof_depth_pipeline.is_none() {
							state.scene_dof_depth_pipeline = Some(handle.create_scene_dof_depth_pipeline(pl)?);
						}
						Some(
							state
								.scene_dof_depth_pipeline
								.as_ref()
								.expect("dof depth pipeline created")
								.raw(),
						)
					} else {
						None
					};
					let color_readback = state.color_readback;
					let supports_indirect_cull = state.supports_indirect_cull;
					let surface_scene_layout = state._surface_layouts.as_ref().map(|l| l.scene_layout);
					let mut retained_fused_ss: Option<Arc<ComputePipeline>> = None;
					let RendererState {
						scene_transparency,
						surface_descriptors,
						slots,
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
						exposure_hist_initialized,
						exposure_gpu_active,
						post_compute_descriptors,
						post_compute_pipelines,
						temporal_descriptors,
						temporal_pipeline,
						temporal_history,
						taa_history,
						motion_history,
						..
					} = &mut *state;

					// Build 2-pass GPU compute auto-exposure pass when active.
					let exposure_pass = if let (
						Some(exp_params),
						Some(ed),
						Some(hist_pipe),
						Some(adapt_pipe),
						Some(hist_buf),
						Some(state_buf),
					) = (
						exposure_params.as_ref(),
						exposure_descriptors.as_ref(),
						exposure_hist_pipeline.as_ref(),
						exposure_adapt_pipeline.as_ref(),
						exposure_hist_buf.as_ref(),
						exposure_state_buf.as_ref(),
					) {
						let gfx = slots[building.slot]
							.graphics
							.as_ref()
							.expect("graphics slot populated");
						let hist_set = ed.write_hist(building.slot, gfx.target.hdr_view, hist_buf.raw())?;
						let mut hist_push = [0u8; 16];
						hist_push[0..4].copy_from_slice(&gfx.target.width.to_le_bytes());
						hist_push[4..8].copy_from_slice(&gfx.target.height.to_le_bytes());
						hist_push[8..12].copy_from_slice(&exp_params.dome_fill.to_le_bytes());
						hist_push[12..16].copy_from_slice(&u32::from(exp_params.premultiplied).to_le_bytes());
						let mut adapt_push = [0u8; 16];
						adapt_push[0..4].copy_from_slice(&exp_params.analytic_luminance.to_le_bytes());
						adapt_push[4..8].copy_from_slice(&AUTO_EXPOSURE_TARGET.to_le_bytes());
						adapt_push[8..12]
							.copy_from_slice(&u32::from(exp_params.reset_adaptation).to_le_bytes());
						Some(SceneExposurePass {
							hist_pipeline: hist_pipe.raw(),
							hist_layout: hist_pipe.layout(),
							hist_set,
							hist_push,
							adapt_pipeline: adapt_pipe.raw(),
							adapt_layout: adapt_pipe.layout(),
							adapt_set: *exposure_adapt_set,
							adapt_push,
							hist_buffer: hist_buf.raw(),
							state_buffer: state_buf.raw(),
							init_clear_hist: !*exposure_hist_initialized,
						})
					} else {
						None
					};

					// Build GPU frustum + two-phase Hi-Z occlusion culling & indirect
					// draw compaction passes for non-wireframe opaque scenes.
					let (mut hiz_pass, cull_pass) = if supports_indirect_cull
						&& !wireframe
						&& let (Some(hd), Some(hp), Some(cd), Some(cp)) = (
							hiz_descriptors.as_ref(),
							hiz_pipeline.as_ref(),
							cull_descriptors.as_ref(),
							cull_pipeline.as_ref(),
						) {
						let opaque_indices: Vec<usize> = draws
							.iter()
							.enumerate()
							.filter(|(_, d)| !d.is_blend)
							.map(|(i, _)| i)
							.collect();
						if !opaque_indices.is_empty() {
							// Group opaque draws into contiguous (cull_back, is_alpha_masked, mat_index)
							// buckets, ordered front-to-back by each bucket's nearest draw for Early-Z.
							type BucketKey = (bool, bool, usize);
							let mut by_key: HashMap<BucketKey, Vec<usize>> = HashMap::new();
							for idx in opaque_indices {
								let d = &draws[idx];
								by_key
									.entry((d.cull_back, d.is_alpha_masked, d.mat_index))
									.or_default()
									.push(idx);
							}
							let mut groups: Vec<(BucketKey, f32, Vec<usize>)> = by_key
								.into_iter()
								.map(|(key, list)| {
									let min_depth = list
										.iter()
										.map(|&i| draws[i].view_depth)
										.fold(f32::INFINITY, f32::min);
									(key, min_depth, list)
								})
								.collect();
							groups.sort_by(|a, b| {
								b.0
									.0
									.cmp(&a.0.0)
									.then_with(|| a.0.1.cmp(&b.0.1))
									.then_with(|| a.1.total_cmp(&b.1))
									.then_with(|| a.0.2.cmp(&b.0.2))
							});
							let opaque_count = draws.iter().filter(|d| !d.is_blend).count();
							let bucket_count = groups.len();
							let mut buckets = Vec::with_capacity(bucket_count);
							let mut cull_inputs_bytes = Vec::with_capacity(opaque_count * 48);
							let mut running_offset = 0u32;
							for (b_idx, ((cull_back, is_alpha_masked, mat_index), _, list)) in
								groups.into_iter().enumerate()
							{
								let max_count = list.len() as u32;
								buckets.push(SceneIndirectBucket {
									cull_back,
									is_alpha_masked,
									material_index: mat_index as u32,
									offset: running_offset,
									max_count,
									bucket_index: b_idx as u32,
								});
								for draw_i in list {
									let d = &draws[draw_i];
									cull_inputs_bytes.extend_from_slice(&d.index_start.to_le_bytes());
									cull_inputs_bytes.extend_from_slice(&d.index_count.to_le_bytes());
									cull_inputs_bytes.extend_from_slice(&d.instance.to_le_bytes());
									cull_inputs_bytes.extend_from_slice(&(b_idx as u32).to_le_bytes());
									cull_inputs_bytes.extend_from_slice(&d.local_center[0].to_le_bytes());
									cull_inputs_bytes.extend_from_slice(&d.local_center[1].to_le_bytes());
									cull_inputs_bytes.extend_from_slice(&d.local_center[2].to_le_bytes());
									cull_inputs_bytes.extend_from_slice(&d.local_radius.to_le_bytes());
									cull_inputs_bytes.extend_from_slice(&running_offset.to_le_bytes());
									cull_inputs_bytes.extend_from_slice(&u32::from(d.is_skinned).to_le_bytes());
									cull_inputs_bytes.extend_from_slice(&0u32.to_le_bytes());
									cull_inputs_bytes.extend_from_slice(&0u32.to_le_bytes());
								}
								running_offset += max_count;
							}
							let inputs_fp = {
								let mut h = 0xcbf2_9ce4_8422_2325_u64;
								for chunk in cull_inputs_bytes.chunks(8) {
									let mut b = [0u8; 8];
									b[..chunk.len()].copy_from_slice(chunk);
									h ^= u64::from_le_bytes(b);
									h = h.wrapping_mul(0x0100_0000_01b3);
								}
								h
							};
							let gfx = slots[building.slot]
								.graphics
								.as_mut()
								.expect("graphics slot populated");
							let scene_w = gfx.target.width;
							let scene_h = gfx.target.height;
							let depth_view = gfx.target.depth_view;
							let hiz = gfx.target.ensure_hiz()?;
							let hiz_image = hiz.image;
							let hiz_sample_view = hiz.sample_view;
							let hiz_w = hiz.width;
							let hiz_h = hiz.height;
							let hiz_mips = hiz.mip_levels;
							let hiz_old_layout = hiz.layout;
							let prev_hiz_vp = hiz.vp;
							let mip_views = hiz.mip_views.clone();
							let need_hiz_writes = gfx.hiz_written_image != Some(hiz_image);
							let hiz_steps = build_hiz_batches(
								hd,
								building.slot,
								[scene_w, scene_h],
								[hiz_w, hiz_h],
								depth_view,
								&mip_views,
								need_hiz_writes,
							)?;
							gfx.hiz_written_image = Some(hiz_image);

							if gfx.cull_inputs_fp != Some(inputs_fp) || gfx.cull_inputs_buf.is_none() {
								write_slot_mesh_buffer(
									&handle,
									&mut gfx.cull_inputs_buf,
									&cull_inputs_bytes,
									vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT,
								)?;
								gfx.cull_inputs_fp = Some(inputs_fp);
							}
							let indirect_bytes = opaque_count * 20;
							let counts_bytes = bucket_count * 4;
							let occluded_bytes = (1 + opaque_count) * 4;
							ensure_slot_device_mesh_buffer(
								&handle,
								&mut gfx.indirect_cmds_buf,
								indirect_bytes,
								vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT
									| vk::BufferUsageFlagBits::INDIRECT_BUFFER_BIT,
							)?;
							ensure_slot_device_mesh_buffer(
								&handle,
								&mut gfx.indirect_counts_buf,
								counts_bytes,
								vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT
									| vk::BufferUsageFlagBits::INDIRECT_BUFFER_BIT
									| vk::BufferUsageFlagBits::TRANSFER_DST_BIT,
							)?;
							ensure_slot_device_mesh_buffer(
								&handle,
								&mut gfx.occluded_buf,
								occluded_bytes,
								vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT
									| vk::BufferUsageFlagBits::TRANSFER_DST_BIT,
							)?;
							let params_total = (SCENE_CULL_PARAMS_STRIDE * 2) as usize;
							ensure_slot_mesh_buffer(
								&handle,
								&mut gfx.cull_params_buf,
								params_total,
								vk::BufferUsageFlagBits::UNIFORM_BUFFER_BIT,
							)?;
							let enable_two_phase = prev_hiz_vp.is_some()
								&& multisample.is_none()
								&& hiz_old_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
							let mut params_bytes = vec![0u8; params_total];
							pack_cull_params(
								&mut params_bytes[0..192],
								prev_hiz_vp.as_ref().unwrap_or(&mvp),
								&frustum,
								opaque_count as u32,
								hiz_w,
								hiz_h,
								hiz_mips,
								enable_two_phase,
								0,
							);
							pack_cull_params(
								&mut params_bytes
									[SCENE_CULL_PARAMS_STRIDE as usize..SCENE_CULL_PARAMS_STRIDE as usize + 192],
								&mvp,
								&frustum,
								opaque_count as u32,
								hiz_w,
								hiz_h,
								hiz_mips,
								true,
								1,
							);
							let params_buf = gfx
								.cull_params_buf
								.as_ref()
								.expect("cull params buffer allocated");
							params_buf.write_and_flush(&params_bytes)?;
							let inst_buf = gfx
								.instance_buf
								.as_ref()
								.expect("scene instance buffer populated");
							let inputs_buf = gfx
								.cull_inputs_buf
								.as_ref()
								.expect("cull inputs buffer populated");
							let indirect_buf = gfx
								.indirect_cmds_buf
								.as_ref()
								.expect("indirect cmds buffer allocated");
							let counts_buf = gfx
								.indirect_counts_buf
								.as_ref()
								.expect("indirect counts buffer allocated");
							let occluded_buf = gfx
								.occluded_buf
								.as_ref()
								.expect("occluded buffer allocated");
							let phase0_set = cd.write_phase(
								building.slot,
								0,
								params_buf.raw(),
								0,
								inst_buf.raw(),
								inst_buf.capacity as u64,
								inputs_buf.raw(),
								cull_inputs_bytes.len() as u64,
								hiz_sample_view,
								indirect_buf.raw(),
								indirect_bytes as u64,
								counts_buf.raw(),
								counts_bytes as u64,
								occluded_buf.raw(),
								occluded_bytes as u64,
							)?;
							let phase1_set = enable_two_phase
								.then(|| {
									cd.write_phase(
										building.slot,
										1,
										params_buf.raw(),
										SCENE_CULL_PARAMS_STRIDE,
										inst_buf.raw(),
										inst_buf.capacity as u64,
										inputs_buf.raw(),
										cull_inputs_bytes.len() as u64,
										hiz_sample_view,
										indirect_buf.raw(),
										indirect_bytes as u64,
										counts_buf.raw(),
										counts_bytes as u64,
										occluded_buf.raw(),
										occluded_bytes as u64,
									)
								})
								.transpose()?;
							let group_count = (opaque_count as u32).div_ceil(SCENE_CULL_WORKGROUP[0]);
							let shared_opaque_push = build_surface_push(&mvp, &Mat4::identity());
							(
								Some(SceneHizPass {
									pipeline: hp.raw(),
									pipeline_layout: hp.layout(),
									hiz_image,
									mip_levels: hiz_mips,
									old_layout: hiz_old_layout,
									steps: hiz_steps,
								}),
								Some(SceneCullPass {
									pipeline: cp.raw(),
									pipeline_layout: cp.layout(),
									phase0_set,
									phase1_set,
									group_count,
									indirect_buffer: indirect_buf.raw(),
									counts_buffer: counts_buf.raw(),
									counts_bytes: counts_bytes as u64,
									occluded_buffer: occluded_buf.raw(),
									push_data: shared_opaque_push,
									buckets,
								}),
							)
						} else {
							(None, None)
						}
					} else {
						(None, None)
					};

					// Ensure dual min/max Hi-Z is built when SSR needs it even if indirect culling didn't run.
					if post_compute_params.do_ssr
						&& hiz_pass.is_none()
						&& let (Some(hd), Some(hp)) = (hiz_descriptors.as_ref(), hiz_pipeline.as_ref())
					{
						let gfx = slots[building.slot]
							.graphics
							.as_mut()
							.expect("graphics slot populated");
						let scene_w = gfx.target.width;
						let scene_h = gfx.target.height;
						let depth_view = gfx.target.depth_view;
						let hiz = gfx.target.ensure_hiz()?;
						let hiz_image = hiz.image;
						let hiz_w = hiz.width;
						let hiz_h = hiz.height;
						let hiz_mips = hiz.mip_levels;
						let hiz_old_layout = hiz.layout;
						let mip_views = hiz.mip_views.clone();
						let need_hiz_writes = gfx.hiz_written_image != Some(hiz_image);
						let hiz_steps = build_hiz_batches(
							hd,
							building.slot,
							[scene_w, scene_h],
							[hiz_w, hiz_h],
							depth_view,
							&mip_views,
							need_hiz_writes,
						)?;
						gfx.hiz_written_image = Some(hiz_image);
						hiz_pass = Some(SceneHizPass {
							pipeline: hp.raw(),
							pipeline_layout: hp.layout(),
							hiz_image,
							mip_levels: hiz_mips,
							old_layout: hiz_old_layout,
							steps: hiz_steps,
						});
					}

					let post_fx_active = post_compute_params.any_active();
					// Build split compute post-processing pass (bloom, SSAO/SSGI, Hi-Z SSR, DoF, sun-occ).
					let post_compute_pass = if post_fx_active
						&& let (Some(pcd), Some(pcp), Some(exp_buf)) = (
							post_compute_descriptors.as_ref(),
							post_compute_pipelines.as_ref(),
							exposure_state_buf.as_ref(),
						) {
						let gfx = slots[building.slot]
							.graphics
							.as_ref()
							.expect("graphics slot populated");
						let full_w = gfx.target.width;
						let full_h = gfx.target.height;
						let hdr_sample_view = gfx.target.hdr_sample_view;
						let depth_view = gfx.target.depth_view;
						let selection_view = gfx.target.selection.view;
						let gb_views = gbuffer_views.unwrap_or([selection_view, selection_view]);
						let trans_depth_view = dof_depth_view.unwrap_or(depth_view);
						let (hiz_sample_view, hiz_w, hiz_h, hiz_mips) = match gfx.target.hiz.as_ref() {
							Some(h) if hiz_pass.is_some() => (h.sample_view, h.width, h.height, h.mip_levels),
							_ => (white_view, 0, 0, 0),
						};
						let pc_t = gfx
							.target
							.post_compute
							.as_ref()
							.expect("post compute targets populated");
						let fx_views = pc_t.fx_views();
						let fx_images = pc_t.fx_images();
						let fx_set = pcd.write_fx(
							building.slot,
							hdr_sample_view,
							depth_view,
							hiz_sample_view,
							gb_views,
							trans_depth_view,
							exp_buf.raw(),
							fx_views,
							pc_t.tile_indirect_buf,
							pc_t.active_tiles_buf,
							pc_t.active_tiles_bytes,
						)?;
						let sun_occ = post_compute_params.sun_flare_xy.map(|sun| {
							let aspect_x = full_w as f32 / full_h.max(1) as f32;
							let tap_y = (sun[2] * 0.75).max(1.0 / full_h.max(1) as f32);
							let tap_x = tap_y / aspect_x;
							let mut push = [0u8; 20];
							push[0..4].copy_from_slice(&sun[0].to_le_bytes());
							push[4..8].copy_from_slice(&sun[1].to_le_bytes());
							push[8..12].copy_from_slice(&tap_x.to_le_bytes());
							push[12..16].copy_from_slice(&tap_y.to_le_bytes());
							push[16..20].copy_from_slice(&1u32.to_le_bytes());
							(pcp.sun_occ.raw(), pcp.sun_occ.layout(), push)
						});
						let bloom = if post_compute_params.do_bloom {
							Some(build_bloom_pass(
								pcd,
								pcp,
								building.slot,
								hdr_sample_view,
								pc_t.bloom_mips as usize,
								&pc_t.bloom_mip_views,
								&pc_t.bloom_dims,
								exp_buf.raw(),
								&post_compute_params,
							)?)
						} else {
							None
						};
						let (ss_lighting, ss_blur, ss_fused, ss_route_timing) =
							if post_compute_params.do_ao || post_compute_params.do_gi {
								let base_ss_flags = u32::from(post_compute_params.do_ao)
									| (u32::from(post_compute_params.do_gi) << 1)
									| (u32::from(post_compute_params.premultiplied) << 2)
									| (u32::from(post_compute_params.gpu_exposure) << 3);
								let ss_runtime_flags = match temporal_prep.as_ref() {
									Some(tp) if !tp.reset_ss => {
										base_ss_flags | (1u32 << 4) | ((tp.frame_idx & 63) << 8)
									}
									_ => base_ss_flags,
								};
								let mut push52 = [0u8; 52];
								push52[0..4].copy_from_slice(&full_w.to_le_bytes());
								push52[4..8].copy_from_slice(&full_h.to_le_bytes());
								push52[8..12].copy_from_slice(&pc_t.half_width.to_le_bytes());
								push52[12..16].copy_from_slice(&pc_t.half_height.to_le_bytes());
								push52[16..20].copy_from_slice(&ss_runtime_flags.to_le_bytes());
								push52[20..24].copy_from_slice(&post_compute_params.ao_radius.to_le_bytes());
								push52[24..28].copy_from_slice(&post_compute_params.pc_exposure.to_le_bytes());
								for (i, v) in post_compute_params.proj[..6].iter().enumerate() {
									push52[28 + i * 4..32 + i * 4].copy_from_slice(&v.to_le_bytes());
								}
								let admission = if post_compute_params.ao_softness > 0.0
									&& let Some(scene_l) = surface_scene_layout
								{
									handle.jit_admit_fused_ss_post(
										base_ss_flags,
										post_compute_params.ao_softness,
										pc_t.half_width,
										pc_t.half_height,
										pcd.fx_layout,
										scene_l,
									)
								} else {
									None
								};
								match admission {
									Some(RenderComputeAdmission::Fused {
										pipeline,
										workgroup,
										signature,
									}) => {
										let mut push56 = [0u8; 56];
										push56[0..52].copy_from_slice(&push52);
										push56[52..56].copy_from_slice(&post_compute_params.ao_softness.to_le_bytes());
										let raw_fused = (pipeline.raw(), pipeline.layout(), push56, workgroup);
										retained_fused_ss = Some(pipeline);
										(
											None,
											None,
											Some(raw_fused),
											Some((signature, ObservedRoute::Specialized)),
										)
									}
									other => {
										let timing = match other {
											Some(RenderComputeAdmission::Split { signature }) => {
												Some((signature, ObservedRoute::Tape))
											}
											_ => None,
										};
										let blur = (post_compute_params.ao_softness > 0.0).then(|| {
											let make_blur = |ax: i32, ay: i32| {
												let mut p = [0u8; 44];
												p[0..4].copy_from_slice(&full_w.to_le_bytes());
												p[4..8].copy_from_slice(&full_h.to_le_bytes());
												p[8..12].copy_from_slice(&pc_t.half_width.to_le_bytes());
												p[12..16].copy_from_slice(&pc_t.half_height.to_le_bytes());
												p[16..20].copy_from_slice(&ax.to_le_bytes());
												p[20..24].copy_from_slice(&ay.to_le_bytes());
												p[24..28].copy_from_slice(&post_compute_params.ao_softness.to_le_bytes());
												for (i, v) in post_compute_params.proj[2..6].iter().enumerate() {
													p[28 + i * 4..32 + i * 4].copy_from_slice(&v.to_le_bytes());
												}
												p
											};
											(
												pcp.ss_blur.raw(),
												pcp.ss_blur.layout(),
												make_blur(1, 0),
												make_blur(0, 1),
											)
										});
										(
											Some((pcp.ss_lighting.raw(), pcp.ss_lighting.layout(), push52)),
											blur,
											None,
											timing,
										)
									}
								}
							} else {
								(None, None, None, None)
							};
						let ssr = post_compute_params.do_ssr.then(|| {
							let mut ssr_flags = u32::from(post_compute_params.premultiplied)
								| (u32::from(post_compute_params.gpu_exposure) << 1);
							if let Some(tp) = temporal_prep.as_ref()
								&& !tp.reset_ssr
							{
								ssr_flags |= (1u32 << 2) | ((tp.frame_idx & 63) << 8);
							}
							let mut push = [0u8; 128];
							push[0..4].copy_from_slice(&full_w.to_le_bytes());
							push[4..8].copy_from_slice(&full_h.to_le_bytes());
							push[8..12].copy_from_slice(&pc_t.half_width.to_le_bytes());
							push[12..16].copy_from_slice(&pc_t.half_height.to_le_bytes());
							push[16..20].copy_from_slice(&hiz_w.to_le_bytes());
							push[20..24].copy_from_slice(&hiz_h.to_le_bytes());
							push[24..28].copy_from_slice(&hiz_mips.to_le_bytes());
							push[28..32].copy_from_slice(&ssr_flags.to_le_bytes());
							for (i, v) in post_compute_params.proj[2..6].iter().enumerate() {
								push[32 + i * 4..36 + i * 4].copy_from_slice(&v.to_le_bytes());
							}
							push[48..112].copy_from_slice(&post_compute_params.inv_vp);
							push[112..116].copy_from_slice(&post_compute_params.pc_exposure.to_le_bytes());
							push[116..120].copy_from_slice(&post_compute_params.proj[6].to_le_bytes());
							push[120..124].copy_from_slice(&post_compute_params.proj[7].to_le_bytes());
							(pcp.ssr.raw(), pcp.ssr.layout(), push)
						});
						let dof = post_compute_params.do_dof.then(|| {
							let mut push = [0u8; 48];
							push[4..8].copy_from_slice(&full_w.to_le_bytes());
							push[8..12].copy_from_slice(&full_h.to_le_bytes());
							push[12..16].copy_from_slice(&pc_t.half_width.to_le_bytes());
							push[16..20].copy_from_slice(&pc_t.half_height.to_le_bytes());
							push[20..24].copy_from_slice(&pc_t.tile_width.to_le_bytes());
							push[24..28].copy_from_slice(&pc_t.tile_height.to_le_bytes());
							push[28..32]
								.copy_from_slice(&u32::from(post_compute_params.premultiplied).to_le_bytes());
							for (i, v) in post_compute_params.proj[2..6].iter().enumerate() {
								push[32 + i * 4..36 + i * 4].copy_from_slice(&v.to_le_bytes());
							}
							(pcp.dof.raw(), pcp.dof.layout(), push)
						});
						let temporal = if let (Some(prep), Some(td), Some(tp), Some(th)) = (
							temporal_prep.as_ref(),
							temporal_descriptors.as_ref(),
							temporal_pipeline.as_ref(),
							temporal_history.as_ref(),
						) {
							let prev_bank = &th.targets.banks[prep.prev_idx];
							let curr_bank = &th.targets.banks[prep.curr_idx];
							let tp_set = td.write_slot(
								building.slot,
								depth_view,
								[fx_views[0], fx_views[2], fx_views[3]],
								prev_bank.views,
								curr_bank.views,
								velocity_view.unwrap_or(white_view),
							)?;
							let tp_flags = u32::from(prep.ss_mask != 0)
								| (u32::from(post_compute_params.do_ssr) << 1)
								| (u32::from(prep.reset_ss) << 2)
								| (u32::from(prep.reset_ssr) << 3)
								| (u32::from(velocity_view.is_some()) << 4);
							let jitter_uv = taa_params.map_or([0.0, 0.0], |t| t.jitter_uv);
							let mut push = [0u8; 116];
							push[0..64].copy_from_slice(&prep.reproj);
							push[64..68].copy_from_slice(&full_w.to_le_bytes());
							push[68..72].copy_from_slice(&full_h.to_le_bytes());
							push[72..76].copy_from_slice(&pc_t.half_width.to_le_bytes());
							push[76..80].copy_from_slice(&pc_t.half_height.to_le_bytes());
							push[80..84].copy_from_slice(&tp_flags.to_le_bytes());
							for (i, v) in post_compute_params.proj[2..6].iter().enumerate() {
								push[84 + i * 4..88 + i * 4].copy_from_slice(&v.to_le_bytes());
							}
							push[100..104].copy_from_slice(&0.14_f32.to_le_bytes());
							push[104..108].copy_from_slice(&0.18_f32.to_le_bytes());
							push[108..112].copy_from_slice(&jitter_uv[0].to_le_bytes());
							push[112..116].copy_from_slice(&jitter_uv[1].to_le_bytes());
							Some(SceneTemporalPass {
								pipeline: tp.raw(),
								pipeline_layout: tp.layout(),
								descriptor_set: tp_set,
								prev_images: prev_bank.images,
								prev_needs_init: th.bank_layouts[prep.prev_idx] == vk::ImageLayout::UNDEFINED,
								curr_images: curr_bank.images,
								curr_old_layout: th.bank_layouts[prep.curr_idx],
								push_data: push,
							})
						} else {
							None
						};
						Some(ScenePostComputePass {
							fx_set,
							half_width: pc_t.half_width,
							half_height: pc_t.half_height,
							tile_width: pc_t.tile_width,
							tile_height: pc_t.tile_height,
							old_fx_layout: pc_t.fx_layout,
							old_bloom_layout: pc_t.bloom_layout,
							fx_images,
							bloom_image: pc_t.bloom_image,
							bloom_mips: pc_t.bloom_mips,
							exposure_state_buffer: exp_buf.raw(),
							tile_indirect_buffer: pc_t.tile_indirect_buf,
							active_tiles_buffer: pc_t.active_tiles_buf,
							sun_occ,
							bloom,
							ss_lighting,
							ss_blur,
							ss_fused,
							ss_route_timing,
							ss_route_timings: None,
							ssr,
							dof,
							temporal,
						})
					} else {
						None
					};

					let material_graph_pipelines = build_material_graph_pipelines(
						&handle,
						wireframe,
						surface_scene_layout,
						multisample,
						mrt_pipelines.is_some(),
						scene_data.as_ref(),
						env_ibl.is_some(),
						light_grid.as_ref().is_some_and(|lg| lg.light_count > 0),
						shadow_layout.is_some(),
						has_world_gi,
						peel_transparency,
						&draws,
						&materials,
						pl,
					);

					let hdr_mips_compute = if hdr_mips
						&& let (Some(pcd), Some(pcp)) = (
							post_compute_descriptors.as_ref(),
							post_compute_pipelines.as_ref(),
						) {
						let gfx = slots[building.slot]
							.graphics
							.as_ref()
							.expect("graphics slot populated");
						let views = &gfx.target.hdr_mip_views;
						if !views.is_empty() && gfx.target.hdr_mip_levels > 1 {
							let count = views.len().min(4);
							let dst_mips = [
								views[0],
								views[1.min(count - 1)],
								views[2.min(count - 1)],
								views[3.min(count - 1)],
							];
							let set = pcd.write_hdr_mips(building.slot, gfx.target.hdr_view, dst_mips)?;
							Some(SceneHdrMipsPass {
								pipeline: pcp.hdr_mips.raw(),
								pipeline_layout: pcp.hdr_mips.layout(),
								descriptor_set: set,
								dst1_width: (gfx.target.width >> 1).max(1),
								dst1_height: (gfx.target.height >> 1).max(1),
								mip_count: count as u32,
							})
						} else {
							None
						}
					} else {
						None
					};

					let light_grid_pass = build_light_grid_pass(
						&handle,
						slots[building.slot]
							.graphics
							.as_mut()
							.expect("graphics slot populated"),
						building.slot,
						surface_descriptors.as_ref().unwrap(),
						light_grid.as_deref(),
						light_grid_descriptors.as_ref(),
						light_grid_pipeline.as_ref(),
						sh_zero,
					)?;

					let ran_hiz = hiz_pass.is_some();
					let ran_exposure = exposure_pass.is_some();
					let post_draw = ScenePostDraw {
						shadow,
						selection_mask,
						pick: pick_pass,
						overlay: overlay_draw,
						gbuffer_pipeline,
						mrt_pipelines,
						z_prepass,
						material_graph_pipelines,
						dof_depth_pipeline,
						dof_reuse_peel_depth,
						transparency: scene_transparency
							.as_ref()
							.filter(|_| peel_transparency)
							.map(|passes| (passes, building.slot)),
						refraction: refraction_view.is_some(),
						refraction_depth: refraction_depth.is_some(),
						hdr_mips,
						hdr_mips_compute,
						meter_copy,
						color_readback,
						multisample,
						pipeline: post_pipeline,
						pipeline_layout: post_layout,
						post_compute_resolve,
						descriptor_set: slots[building.slot]
							.graphics
							.as_ref()
							.expect("graphics slot populated")
							.post_set,
						push_data: post.to_vec(),
						hiz: hiz_pass,
						cull: cull_pass,
						light_grid: light_grid_pass,
						exposure: exposure_pass,
						post_compute: post_compute_pass,
						taa: taa_pass,
						velocity: velocity_pass,
					};
					let transform_dispatch = transform
						.map(|params| {
							let gfx = slots[building.slot]
								.graphics
								.as_ref()
								.expect("graphics slot populated");
							let nodes = gfx.node_buf.as_ref().expect("scene node buffer populated");
							let instances = gfx
								.instance_buf
								.as_ref()
								.expect("scene instance buffer populated");
							let node_count = u64::from(params.node_count);
							let set = transform_descriptors
								.as_ref()
								.ok_or_else(|| {
									Error::failed_precondition("scene-transform descriptor arena unavailable")
								})?
								.write_slot(
									building.slot,
									nodes.raw(),
									node_count * SCENE_NODE_STRIDE as u64,
									instances.raw(),
									node_count * SURFACE_INSTANCE_STRIDE as u64,
								)?;
							let pipeline = transform_pipeline.as_ref().ok_or_else(|| {
								Error::failed_precondition("scene-transform pipeline unavailable")
							})?;
							let group_count = params.node_count.div_ceil(SCENE_TRANSFORM_WORKGROUP[0]);
							if group_count > pipeline.max_dispatch_group_count()[0] {
								return Err(Error::resource_exhausted(
									"scene node count exceeds compute dispatch limits",
								));
							}
							Ok(SceneTransformDispatch {
								pipeline: pipeline.clone(),
								descriptor_set: set,
								node_count: params.node_count,
								tangents: u32::from(params.tangents),
								max_depth: params.max_depth,
								group_count,
								node_buffer: nodes.raw(),
								node_size: node_count * SCENE_NODE_STRIDE as u64,
								instance_buffer: instances.raw(),
								instance_size: node_count * SURFACE_INSTANCE_STRIDE as u64,
							})
						})
						.transpose()?;
					let skinning_dispatch = skinning
						.map(|params| {
							let slot_ref = &slots[building.slot];
							let gfx = slot_ref.graphics.as_ref().expect("graphics slot populated");
							let mesh = slot_ref
								.scene_mesh
								.as_ref()
								.expect("skinned scene mesh populated");
							let records = mesh
								.skin_records
								.as_ref()
								.expect("skin records buffer populated");
							let palette = gfx
								.skin_palette_buf
								.as_ref()
								.expect("skin palette buffer populated");
							let out_vb = gfx
								.deformed_vertex_buf
								.as_ref()
								.expect("deformed vertex buffer populated");
							let records_size = u64::from(params.record_count) * SKIN_RECORD_STRIDE as u64;
							let set = skinning_descriptors
								.as_ref()
								.ok_or_else(|| {
									Error::failed_precondition("scene-skinning descriptor arena unavailable")
								})?
								.write_slot(
									building.slot,
									mesh.vertices.raw(),
									params.vertex_bytes,
									records.raw(),
									records_size,
									palette.raw(),
									params.palette_bytes,
									out_vb.raw(),
									params.vertex_bytes,
								)?;
							let pipeline = skinning_pipeline
								.as_ref()
								.ok_or_else(|| Error::failed_precondition("scene-skinning pipeline unavailable"))?;
							let group_count = params.record_count.div_ceil(SCENE_SKINNING_WORKGROUP[0]);
							if group_count > pipeline.max_dispatch_group_count()[0] {
								return Err(Error::resource_exhausted(
									"skinned vertex count exceeds compute dispatch limits",
								));
							}
							Ok(SceneSkinningDispatch {
								pipeline: pipeline.clone(),
								descriptor_set: set,
								push_data: params.record_count.to_le_bytes(),
								group_count,
								pre_copy: params.init_copy.then_some((
									mesh.vertices.raw(),
									out_vb.raw(),
									params.vertex_bytes,
								)),
								bind_buffer: mesh.vertices.raw(),
								bind_size: params.vertex_bytes,
								records_buffer: records.raw(),
								records_size,
								palette_buffer: palette.raw(),
								palette_size: params.palette_bytes,
								out_buffer: out_vb.raw(),
								out_size: params.vertex_bytes,
							})
						})
						.transpose()?;
					let slot_mut = &mut slots[building.slot];
					let gfx_mut = slot_mut.graphics.as_mut().expect("graphics slot populated");
					let (vertices, indices) = if use_deformed_vertices {
						let mesh = slot_mut
							.scene_mesh
							.as_ref()
							.expect("skinned scene mesh populated");
						(
							gfx_mut
								.deformed_vertex_buf
								.as_ref()
								.expect("deformed vertex buffer populated"),
							mesh.indices.as_ref(),
						)
					} else if let Some(mesh) = &slot_mut.scene_mesh {
						(mesh.vertices.as_ref(), mesh.indices.as_ref())
					} else {
						(
							gfx_mut
								.vertex_buf
								.as_ref()
								.expect("scene vertex buffer populated"),
							gfx_mut
								.index_buf
								.as_ref()
								.expect("scene index buffer populated"),
						)
					};
					let submitted_event = handle.record_and_submit_scene_frame(
						&mut gfx_mut.target,
						vertices,
						indices,
						gfx_mut
							.instance_buf
							.as_ref()
							.expect("scene instance buffer populated"),
						&gfx_mut.scene_uniform,
						clear,
						vk::ShaderStageFlagBits::VERTEX_BIT | vk::ShaderStageFlagBits::FRAGMENT_BIT,
						p,
						blend_p,
						cull_p,
						pl,
						scene_set,
						&draw_cmds,
						grid_draw.as_ref(),
						&post_draw,
						transform_dispatch.as_ref(),
						skinning_dispatch.as_ref(),
					)?;
					if let Some(specialized) = specialized_post {
						submitted_event.retain_until_complete(specialized);
					}
					if let Some(specialized_comp) = specialized_post_comp {
						submitted_event.retain_until_complete(specialized_comp);
					}
					if let Some(fused_ss) = retained_fused_ss {
						submitted_event.retain_until_complete(fused_ss);
					}
					if let Some(old_tp) = retained_old_temporal {
						submitted_event.retain_until_complete(old_tp);
					}
					if let Some(old_taa) = retained_old_taa {
						submitted_event.retain_until_complete(old_taa);
					}
					for old_buf in retained_old_motion {
						submitted_event.retain_until_complete(Arc::new(old_buf));
					}
					if let Some(mp) = motion_prep {
						motion_history.prev_vp = Some(unjittered_vp);
						motion_history.prev_scene_fp = mp.scene_fp;
						motion_history.prev_nodes_fp = mp.nodes_fp;
						motion_history.prev_deformed_base_fp = mp.deformed_base_fp;
						motion_history.prev_skin_fp = mp.skin_fp;
						motion_history.prev_instance_bytes = mp.instance_bytes;
						motion_history.prev_deformed_bytes = mp.deformed_bytes;
					}
					if let (Some(prep), Some(th)) = (temporal_prep, temporal_history.as_mut()) {
						th.bank_layouts[prep.curr_idx] = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
						th.bank_layouts[prep.prev_idx] = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
						th.write_bank ^= 1;
						th.frame_index = th.frame_index.wrapping_add(1);
						th.prev_vp = Some(unjittered_vp);
						th.prev_proj_fp = prep.proj_fp;
						th.prev_scene_fp = prep.scene_fp;
						th.prev_ss_mask = prep.ss_mask;
						th.prev_ssr_active = post_compute_params.do_ssr;
					}
					if let (Some(prep), Some(th)) = (taa_prep, taa_history.as_mut()) {
						th.bank_layouts[prep.curr_idx] = vk::ImageLayout::GENERAL;
						th.bank_layouts[prep.prev_idx] = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
						th.write_bank ^= 1;
						th.frame_index = th.frame_index.wrapping_add(1);
						th.prev_vp = Some(unjittered_vp);
						th.prev_proj_fp = prep.proj_fp;
						th.prev_scene_fp = prep.scene_fp;
					}
					gfx_mut.nodes_fingerprint = pending_nodes_fp;
					if use_deformed_vertices {
						gfx_mut.deformed_base_fp = pending_deformed_base_fp;
						gfx_mut.skin_palette_fp = pending_skin_palette_fp;
					}
					if ran_hiz && let Some(hiz) = gfx_mut.target.hiz_mut() {
						hiz.vp = Some(mvp);
					}
					if ran_exposure {
						*exposure_hist_initialized = true;
						exposure_gpu_active.set(true);
					}
					slot_mut.meter_valid = hdr_mips && meter_copy;
					Ok((submitted_event, has_gpu_overlay))
				})();
				let (producer, has_gpu_overlay) = match submitted {
					Ok(pair) => pair,
					Err(error) => {
						self.release_slot(building.slot, building.generation);
						return Err(error);
					}
				};
				let texture = {
					let state = self.state.borrow();
					let gfx = state.slots[building.slot]
						.graphics
						.as_ref()
						.expect("graphics slot populated");
					texture_from_render_target(
						handle,
						self.state.clone(),
						RenderTargetLease {
							slot: building.slot,
							generation: building.generation,
						},
						gfx.target.color_image,
						gfx.target.color_view,
						gfx.target.width,
						gfx.target.height,
					)
				};
				{
					let mut state = self.state.borrow_mut();
					state.slots[building.slot].state = SlotState::Submitted(producer.clone());
					state.slots[building.slot].sampled_images = sampled_images;
					state.slots[building.slot].texture_lease = Some(texture.lease_weak());
				}
				Ok(RenderFrame {
					slot: building.slot,
					generation: building.generation,
					texture,
					producer,
					is_graphics: true,
					has_gpu_overlay,
					state: Rc::downgrade(&self.state),
					released: false,
				})
			}

			// ── Single-draw graphics sources ──────────────────────────────────
			source => {
				let (index_count, push_bytes, push_stages, pipeline_vk, pipeline_layout, descriptor_sets) =
					{
						let state = self.state.borrow();
						self.resolve_graphics_source(&state, building.slot, &source)
					}?;
				let vertexless = matches!(source, BuildingSource::CanvasGrid { .. });
				let sampled_image = match &source {
					BuildingSource::Unlit { texture, .. } => Some(texture.clone()),
					_ => None,
				};
				let handle = self.runtime.handle();
				let producer = {
					let mut state = self.state.borrow_mut();
					let slot = &mut state.slots[building.slot];
					let gfx = slot.graphics.as_mut().expect("graphics slot populated");
					let result = if vertexless {
						handle.record_and_submit_vertexless_frame(
							&mut gfx.target,
							index_count,
							self.config.clear_color.to_array(),
							&push_bytes,
							push_stages,
							pipeline_vk,
							pipeline_layout,
							&descriptor_sets,
						)
					} else {
						handle.record_and_submit_mesh_frame(
							&mut gfx.target,
							gfx
								.vertex_buf
								.as_ref()
								.expect("indexed source has vertex buffer"),
							gfx
								.index_buf
								.as_ref()
								.expect("indexed source has index buffer"),
							index_count,
							self.config.clear_color.to_array(),
							&push_bytes,
							push_stages,
							pipeline_vk,
							pipeline_layout,
							&descriptor_sets,
						)
					};
					match result {
						Ok(event) => event,
						Err(e) => {
							slot.state = SlotState::Free;
							slot.sampled_images.clear();
							slot.env_prefiltered = None;
							return Err(e);
						}
					}
				};
				let texture = {
					let state = self.state.borrow();
					let gfx = state.slots[building.slot]
						.graphics
						.as_ref()
						.expect("graphics slot populated");
					texture_from_render_target(
						handle,
						self.state.clone(),
						RenderTargetLease {
							slot: building.slot,
							generation: building.generation,
						},
						gfx.target.color_image,
						gfx.target.color_view,
						gfx.target.width,
						gfx.target.height,
					)
				};
				{
					let mut state = self.state.borrow_mut();
					state.slots[building.slot].state = SlotState::Submitted(producer.clone());
					state.slots[building.slot]
						.sampled_images
						.extend(sampled_image);
					state.slots[building.slot].texture_lease = Some(texture.lease_weak());
				}
				Ok(RenderFrame {
					slot: building.slot,
					generation: building.generation,
					texture,
					producer,
					is_graphics: true,
					has_gpu_overlay: false,
					state: Rc::downgrade(&self.state),
					released: false,
				})
			}
		}
	}
}

struct TemporalPrep {
	curr_idx: usize,
	prev_idx: usize,
	reset_ss: bool,
	reset_ssr: bool,
	frame_idx: u32,
	reproj: [u8; 64],
	proj_fp: u64,
	scene_fp: u64,
	ss_mask: u8,
}

type TemporalPostViews = (
	[vk::ImageView; 6],
	Option<TemporalPrep>,
	Option<Arc<crate::runtime::TemporalHistoryTargets>>,
);

#[inline(never)]
fn prepare_temporal_post_views(
	handle: &crate::runtime::RuntimeHandle,
	state: &mut RendererState,
	slot: usize,
	post_compute_params: &ScenePostComputeParams,
	mvp: &Mat4,
	white_view: vk::ImageView,
) -> Result<TemporalPostViews> {
	if !post_compute_params.any_active() {
		return Ok(([white_view; 6], None, None));
	}
	let (views, half_w, half_h) = {
		let pc = state.slots[slot]
			.graphics
			.as_mut()
			.expect("graphics slot populated")
			.target
			.ensure_post_compute()?;
		(pc.post_resolve_views(), pc.half_width, pc.half_height)
	};
	let want_temporal =
		(post_compute_params.do_ao || post_compute_params.do_gi || post_compute_params.do_ssr)
			&& state.temporal_descriptors.is_some()
			&& state.temporal_pipeline.is_some();
	if !want_temporal {
		return Ok((views, None, None));
	}
	let mut retained_old_temporal = None;
	let need_alloc = state
		.temporal_history
		.as_ref()
		.is_none_or(|th| th.targets.half_width != half_w || th.targets.half_height != half_h);
	if need_alloc {
		if let Some(old) = state.temporal_history.take() {
			retained_old_temporal = Some(old.targets);
		}
		let targets = Arc::new(handle.create_temporal_history_targets(half_w, half_h)?);
		state.temporal_history = Some(TemporalHistoryState {
			targets,
			bank_layouts: [vk::ImageLayout::UNDEFINED; 2],
			write_bank: 0,
			frame_index: 0,
			prev_vp: None,
			prev_proj_fp: 0,
			prev_scene_fp: 0,
			prev_ss_mask: 0,
			prev_ssr_active: false,
		});
	}
	let proj_fp = {
		let mut h = 0xcbf2_9ce4_8422_2325_u64;
		for &v in &post_compute_params.proj[..6] {
			h ^= u64::from(v.to_bits());
			h = h.wrapping_mul(0x0100_0000_01b3);
		}
		h
	};
	let scene_fp = state.exposure_scene_fp.get();
	let ss_mask = u8::from(post_compute_params.do_ao) | (u8::from(post_compute_params.do_gi) << 1);
	let th = state
		.temporal_history
		.as_ref()
		.expect("temporal history populated");
	let curr_idx = th.write_bank;
	let prev_idx = 1 - curr_idx;
	let reproj =
		th.prev_vp
			.as_ref()
			.zip(mvp.try_inverse(0.0).as_ref())
			.map(|(prev_vp, inv_cur_vp)| {
				let mut m = [[0.0f32; 4]; 4];
				for (r, row) in m.iter_mut().enumerate() {
					for (c, cell) in row.iter_mut().enumerate() {
						*cell = inv_cur_vp.m[r][0] * prev_vp.m[0][c]
							+ inv_cur_vp.m[r][1] * prev_vp.m[1][c]
							+ inv_cur_vp.m[r][2] * prev_vp.m[2][c]
							+ inv_cur_vp.m[r][3] * prev_vp.m[3][c];
					}
				}
				let mut bytes = [0u8; 64];
				for (i, &val) in m.iter().flatten().enumerate() {
					bytes[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
				}
				bytes
			});
	let base_reset = reproj.is_none()
		|| th.prev_proj_fp != proj_fp
		|| th.prev_scene_fp != scene_fp
		|| th.bank_layouts[prev_idx] == vk::ImageLayout::UNDEFINED;
	let reset_ss = base_reset || th.prev_ss_mask != ss_mask;
	let reset_ssr = base_reset || !th.prev_ssr_active;
	let mut out_views = views;
	if ss_mask != 0 {
		out_views[1] = th.targets.banks[curr_idx].views[1];
	}
	if post_compute_params.do_ssr {
		out_views[2] = th.targets.banks[curr_idx].views[2];
		out_views[3] = th.targets.banks[curr_idx].views[3];
	}
	Ok((
		out_views,
		Some(TemporalPrep {
			curr_idx,
			prev_idx,
			reset_ss,
			reset_ssr,
			frame_idx: th.frame_index,
			reproj: reproj.unwrap_or([0u8; 64]),
			proj_fp,
			scene_fp,
			ss_mask,
		}),
		retained_old_temporal,
	))
}

struct TaaPrep {
	curr_idx: usize,
	prev_idx: usize,
	proj_fp: u64,
	scene_fp: u64,
}

type TaaPrepared = (
	Option<crate::runtime::SceneTaaPass>,
	Option<TaaPrep>,
	Option<Arc<crate::runtime::TaaHistoryTargets>>,
);

struct MotionPrep {
	scene_fp: u64,
	nodes_fp: Option<u64>,
	deformed_base_fp: Option<u64>,
	skin_fp: Option<u64>,
	instance_bytes: usize,
	deformed_bytes: usize,
}

type VelocityPrepared = (
	Option<crate::runtime::SceneVelocityPass>,
	Option<vk::ImageView>,
	Option<MotionPrep>,
	Vec<crate::runtime::MeshBuffer>,
);

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn prepare_velocity_pass(
	handle: &crate::runtime::RuntimeHandle,
	state: &mut RendererState,
	slot: usize,
	wireframe: bool,
	multisampled: bool,
	temporal_active: bool,
	use_deformed_vertices: bool,
	motion_extents: (usize, usize),
	pending_nodes_fp: Option<u64>,
	pending_deformed_base_fp: Option<u64>,
	pending_skin_palette_fp: Option<u64>,
	cur_vp: &Mat4,
) -> Result<VelocityPrepared> {
	let (instance_bytes, deformed_bytes) = motion_extents;
	if !temporal_active || wireframe || instance_bytes == 0 {
		return Ok((None, None, None, Vec::new()));
	}
	let Some(vel_pipe) = state.scene_velocity_pipeline.as_ref() else {
		return Ok((None, None, None, Vec::new()));
	};
	let vel_raw = vel_pipe.raw();
	let vel_layout = vel_pipe.layout();
	let scene_fp = state.exposure_scene_fp.get();
	let mut retained = Vec::new();
	let mh = &mut state.motion_history;
	let nodes_changed = mh.prev_nodes_fp != pending_nodes_fp;
	let skin_changed = use_deformed_vertices && mh.prev_skin_fp != pending_skin_palette_fp;
	let has_prev_valid = mh.prev_vp.is_some()
		&& mh.prev_scene_fp == scene_fp
		&& mh.prev_instance_buf.is_some()
		&& mh.prev_instance_bytes == instance_bytes
		&& (!use_deformed_vertices
			|| (mh.prev_deformed_vb.is_some()
				&& mh.prev_deformed_bytes == deformed_bytes
				&& mh.prev_deformed_base_fp == pending_deformed_base_fp));

	let (render, vel_view) = if has_prev_valid && (nodes_changed || skin_changed) && !multisampled {
		let prev_inst = mh
			.prev_instance_buf
			.as_ref()
			.expect("prev instance buf checked")
			.raw();
		let prev_vb = if use_deformed_vertices {
			mh.prev_deformed_vb
				.as_ref()
				.expect("prev deformed vb checked")
				.raw()
		} else {
			let slot_ref = &state.slots[slot];
			if let Some(mesh) = &slot_ref.scene_mesh {
				mesh.vertices.raw()
			} else {
				slot_ref
					.graphics
					.as_ref()
					.and_then(|g| g.vertex_buf.as_ref())
					.expect("vertex buf populated")
					.raw()
			}
		};
		let prev_vp = mh.prev_vp.expect("prev vp checked");
		let mut push_data = [0u8; 128];
		for (i, &v) in cur_vp.m.iter().flatten().enumerate() {
			push_data[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
		}
		for (i, &v) in prev_vp.m.iter().flatten().enumerate() {
			push_data[64 + i * 4..68 + i * 4].copy_from_slice(&v.to_le_bytes());
		}
		let (vel_img, vel_v) = state.slots[slot]
			.graphics
			.as_mut()
			.expect("graphics slot populated")
			.target
			.ensure_velocity()?;
		(
			Some(crate::runtime::SceneVelocityRender {
				pipeline: vel_raw,
				pipeline_layout: vel_layout,
				velocity_image: vel_img,
				velocity_view: vel_v,
				prev_vertex_buffer: prev_vb,
				prev_instance_buffer: prev_inst,
				push_data,
			}),
			Some(vel_v),
		)
	} else {
		(None, None)
	};

	let mh = &mut state.motion_history;
	let need_inst_snap = !has_prev_valid || nodes_changed;
	let snapshot_instances = if need_inst_snap {
		let usage =
			vk::BufferUsageFlagBits::VERTEX_BUFFER_BIT | vk::BufferUsageFlagBits::TRANSFER_DST_BIT;
		if mh
			.prev_instance_buf
			.as_ref()
			.is_none_or(|b| b.capacity < instance_bytes)
		{
			if let Some(old) = mh.prev_instance_buf.take() {
				retained.push(old);
			}
			mh.prev_instance_buf =
				Some(handle.allocate_device_local_mesh_buffer(instance_bytes.max(4), usage)?);
		}
		mh.prev_instance_buf
			.as_ref()
			.map(|b| (b.raw(), instance_bytes as u64))
	} else {
		None
	};
	let need_vb_snap =
		use_deformed_vertices && deformed_bytes > 0 && (!has_prev_valid || skin_changed);
	let snapshot_vertices = if need_vb_snap {
		let usage =
			vk::BufferUsageFlagBits::VERTEX_BUFFER_BIT | vk::BufferUsageFlagBits::TRANSFER_DST_BIT;
		if mh
			.prev_deformed_vb
			.as_ref()
			.is_none_or(|b| b.capacity < deformed_bytes)
		{
			if let Some(old) = mh.prev_deformed_vb.take() {
				retained.push(old);
			}
			mh.prev_deformed_vb =
				Some(handle.allocate_device_local_mesh_buffer(deformed_bytes.max(4), usage)?);
		}
		mh.prev_deformed_vb
			.as_ref()
			.map(|b| (b.raw(), deformed_bytes as u64))
	} else {
		None
	};

	let pass = (render.is_some() || snapshot_instances.is_some() || snapshot_vertices.is_some())
		.then_some(crate::runtime::SceneVelocityPass {
			render,
			snapshot_instances,
			snapshot_vertices,
		});
	let prep = Some(MotionPrep {
		scene_fp,
		nodes_fp: pending_nodes_fp,
		deformed_base_fp: pending_deformed_base_fp,
		skin_fp: pending_skin_palette_fp,
		instance_bytes,
		deformed_bytes,
	});
	Ok((pass, vel_view, prep, retained))
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn prepare_taa_pass(
	handle: &crate::runtime::RuntimeHandle,
	state: &mut RendererState,
	slot: usize,
	taa_params: Option<SceneTaaParams>,
	post_compute_params: &ScenePostComputeParams,
	unjittered_vp: &Mat4,
	velocity_view: Option<vk::ImageView>,
	white_view: vk::ImageView,
) -> Result<TaaPrepared> {
	let Some(params) = taa_params else {
		if let Some(th) = state.taa_history.as_mut() {
			th.prev_vp = None;
		}
		return Ok((None, None, None));
	};
	let (width, height, depth_view, color_view, color_supports_storage) = {
		let gfx = state.slots[slot]
			.graphics
			.as_ref()
			.expect("graphics slot populated");
		(
			gfx.target.width,
			gfx.target.height,
			gfx.target.depth_view,
			gfx.target.color_view,
			gfx.target.color_supports_storage,
		)
	};
	if !color_supports_storage || state.taa_descriptors.is_none() || state.taa_pipeline.is_none() {
		return Ok((None, None, None));
	}
	let mut retained_old_taa = None;
	let need_alloc = state
		.taa_history
		.as_ref()
		.is_none_or(|th| th.targets.width != width || th.targets.height != height);
	if need_alloc {
		if let Some(old) = state.taa_history.take() {
			retained_old_taa = Some(old.targets);
		}
		let targets = Arc::new(handle.create_taa_history_targets(width, height)?);
		state.taa_history = Some(TaaHistoryState {
			targets,
			bank_layouts: [vk::ImageLayout::UNDEFINED; 2],
			write_bank: 0,
			frame_index: 0,
			prev_vp: None,
			prev_proj_fp: 0,
			prev_scene_fp: 0,
		});
	}
	let proj_fp = {
		let mut h = 0xcbf2_9ce4_8422_2325_u64;
		for &v in &post_compute_params.proj[..6] {
			h ^= u64::from(v.to_bits());
			h = h.wrapping_mul(0x0100_0000_01b3);
		}
		h
	};
	let scene_fp = state.exposure_scene_fp.get();
	let th = state.taa_history.as_ref().expect("TAA history populated");
	let curr_idx = th.write_bank;
	let prev_idx = 1 - curr_idx;
	let reproj = th
		.prev_vp
		.as_ref()
		.zip(unjittered_vp.try_inverse(0.0).as_ref())
		.map(|(prev_vp, inv_cur_vp)| {
			let mut m = [[0.0f32; 4]; 4];
			for (r, row) in m.iter_mut().enumerate() {
				for (c, cell) in row.iter_mut().enumerate() {
					*cell = inv_cur_vp.m[r][0] * prev_vp.m[0][c]
						+ inv_cur_vp.m[r][1] * prev_vp.m[1][c]
						+ inv_cur_vp.m[r][2] * prev_vp.m[2][c]
						+ inv_cur_vp.m[r][3] * prev_vp.m[3][c];
				}
			}
			let mut bytes = [0u8; 64];
			for (i, &val) in m.iter().flatten().enumerate() {
				bytes[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
			}
			bytes
		});
	let reset_history = reproj.is_none()
		|| th.prev_proj_fp != proj_fp
		|| th.prev_scene_fp != scene_fp
		|| th.bank_layouts[prev_idx] == vk::ImageLayout::UNDEFINED;
	let td = state
		.taa_descriptors
		.as_ref()
		.expect("TAA descriptors checked");
	let tp = state.taa_pipeline.as_ref().expect("TAA pipeline checked");
	let set = td.write_slot(
		slot,
		th.targets.staging_color.view,
		depth_view,
		th.targets.history[prev_idx].view,
		th.targets.history[curr_idx].view,
		color_view,
		velocity_view.unwrap_or(white_view),
	)?;
	let flags = u32::from(reset_history)
		| (u32::from(params.sharpen) << 1)
		| (u32::from(velocity_view.is_some()) << 2);
	let mut push_data = [0u8; 96];
	push_data[0..64].copy_from_slice(&reproj.unwrap_or([0u8; 64]));
	push_data[64..68].copy_from_slice(&width.to_le_bytes());
	push_data[68..72].copy_from_slice(&height.to_le_bytes());
	push_data[72..76].copy_from_slice(&flags.to_le_bytes());
	push_data[76..80].copy_from_slice(&0.08_f32.to_le_bytes());
	push_data[80..84].copy_from_slice(&0.22_f32.to_le_bytes());
	push_data[84..88].copy_from_slice(&0.15_f32.to_le_bytes());
	push_data[88..92].copy_from_slice(&params.jitter_uv[0].to_le_bytes());
	push_data[92..96].copy_from_slice(&params.jitter_uv[1].to_le_bytes());
	Ok((
		Some(crate::runtime::SceneTaaPass {
			pipeline: tp.raw(),
			pipeline_layout: tp.layout(),
			descriptor_set: set,
			staging_image: th.targets.staging_color.image,
			staging_view: th.targets.staging_color.view,
			prev_history_image: th.targets.history[prev_idx].image,
			prev_history_layout: th.bank_layouts[prev_idx],
			out_history_image: th.targets.history[curr_idx].image,
			push_data,
		}),
		Some(TaaPrep {
			curr_idx,
			prev_idx,
			proj_fp,
			scene_fp,
		}),
		retained_old_taa,
	))
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn build_bloom_pass(
	pcd: &crate::runtime::ScenePostComputeDescriptors,
	pcp: &crate::runtime::ScenePostComputePipelines,
	slot: usize,
	hdr_sample_view: vk::ImageView,
	mips: usize,
	bloom_mip_views: &[vk::ImageView],
	bloom_dims: &[[u32; 2]],
	exp_buf_raw: vk::Buffer,
	post_compute_params: &ScenePostComputeParams,
) -> Result<(vk::Pipeline, vk::PipelineLayout, Vec<SceneBloomStep>)> {
	let mut steps = Vec::with_capacity(mips + 1);
	let mut step_idx = 0usize;
	{
		let dst_v = bloom_mip_views[0];
		let [dw, dh] = bloom_dims[0];
		let set = pcd.write_bloom_step(
			slot,
			step_idx,
			hdr_sample_view,
			dst_v,
			[dst_v, dst_v],
			exp_buf_raw,
		)?;
		step_idx += 1;
		let mut push = [0u8; 32];
		push[0..4].copy_from_slice(&0u32.to_le_bytes());
		push[4..8].copy_from_slice(&dw.to_le_bytes());
		push[8..12].copy_from_slice(&dh.to_le_bytes());
		push[12..16].copy_from_slice(&post_compute_params.bloom_threshold.to_le_bytes());
		push[16..20].copy_from_slice(&post_compute_params.pc_exposure.to_le_bytes());
		push[20..24].copy_from_slice(&u32::from(post_compute_params.gpu_exposure).to_le_bytes());
		push[24..28].copy_from_slice(&0.85_f32.to_le_bytes());
		push[28..32].copy_from_slice(&1u32.to_le_bytes());
		steps.push(SceneBloomStep {
			descriptor_set: set,
			dst_mip: 0,
			mip_count: 1,
			pre_general_barrier: false,
			dst_width: dw,
			dst_height: dh,
			push_data: push,
		});
	}
	if mips > 1 {
		let spd_mips = (mips - 1).min(3);
		let dst1 = bloom_mip_views[1];
		let dst2 = bloom_mip_views[2.min(mips - 1)];
		let dst3 = bloom_mip_views[3.min(mips - 1)];
		let [dw, dh] = bloom_dims[1];
		let set = pcd.write_bloom_step(
			slot,
			step_idx,
			bloom_mip_views[0],
			dst1,
			[dst2, dst3],
			exp_buf_raw,
		)?;
		step_idx += 1;
		let mut push = [0u8; 32];
		push[0..4].copy_from_slice(&3u32.to_le_bytes());
		push[4..8].copy_from_slice(&dw.to_le_bytes());
		push[8..12].copy_from_slice(&dh.to_le_bytes());
		push[12..16].copy_from_slice(&post_compute_params.bloom_threshold.to_le_bytes());
		push[16..20].copy_from_slice(&post_compute_params.pc_exposure.to_le_bytes());
		push[20..24].copy_from_slice(&u32::from(post_compute_params.gpu_exposure).to_le_bytes());
		push[24..28].copy_from_slice(&0.85_f32.to_le_bytes());
		push[28..32].copy_from_slice(&(spd_mips as u32).to_le_bytes());
		steps.push(SceneBloomStep {
			descriptor_set: set,
			dst_mip: 1,
			mip_count: spd_mips as u32,
			pre_general_barrier: false,
			dst_width: dw,
			dst_height: dh,
			push_data: push,
		});
	}
	for mip in (0..mips.saturating_sub(1)).rev() {
		let src_v = bloom_mip_views[mip + 1];
		let dst_v = bloom_mip_views[mip];
		let [dw, dh] = bloom_dims[mip];
		let set = pcd.write_bloom_step(slot, step_idx, src_v, dst_v, [dst_v, dst_v], exp_buf_raw)?;
		step_idx += 1;
		let mut push = [0u8; 32];
		push[0..4].copy_from_slice(&2u32.to_le_bytes());
		push[4..8].copy_from_slice(&dw.to_le_bytes());
		push[8..12].copy_from_slice(&dh.to_le_bytes());
		push[12..16].copy_from_slice(&post_compute_params.bloom_threshold.to_le_bytes());
		push[16..20].copy_from_slice(&post_compute_params.pc_exposure.to_le_bytes());
		push[20..24].copy_from_slice(&u32::from(post_compute_params.gpu_exposure).to_le_bytes());
		push[24..28].copy_from_slice(&0.85_f32.to_le_bytes());
		push[28..32].copy_from_slice(&1u32.to_le_bytes());
		steps.push(SceneBloomStep {
			descriptor_set: set,
			dst_mip: mip as u32,
			mip_count: 1,
			pre_general_barrier: mip == 0,
			dst_width: dw,
			dst_height: dh,
			push_data: push,
		});
	}
	Ok((pcp.bloom.raw(), pcp.bloom.layout(), steps))
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn build_material_graph_pipelines(
	handle: &crate::runtime::RuntimeHandle,
	wireframe: bool,
	surface_scene_layout: Option<vk::DescriptorSetLayout>,
	multisample: Option<(vk::SampleCountFlags, vk::ResolveModeFlags)>,
	use_mrt: bool,
	scene_data: &[u8; SCENE_LIGHTS_SIZE],
	has_env_ibl: bool,
	has_clustered_lights: bool,
	has_shadow_layout: bool,
	has_world_gi: bool,
	peel_transparency: bool,
	draws: &[PendingDraw],
	materials: &[PendingMaterial],
	pl: vk::PipelineLayout,
) -> Vec<[Option<Arc<GraphicsPipeline>>; 3]> {
	let Some(scene_layout) = surface_scene_layout.filter(|_| !wireframe) else {
		return Vec::new();
	};
	let samples = multisample.map_or(vk::SampleCountFlags::_1_BIT, |(s, _)| s);
	let use_ibl = i32::from_le_bytes(
		scene_data[SCENE_LIGHTS_USE_IBL_OFF..SCENE_LIGHTS_USE_IBL_OFF + 4]
			.try_into()
			.unwrap(),
	) != 0;
	let ibl_ready = use_ibl && has_env_ibl;
	let pt_count = i32::from_le_bytes(
		scene_data[SCENE_LIGHTS_PT_COUNT_OFF..SCENE_LIGHTS_PT_COUNT_OFF + 4]
			.try_into()
			.unwrap(),
	);
	let spot_count = i32::from_le_bytes(
		scene_data[SCENE_LIGHTS_SPOT_COUNT_OFF..SCENE_LIGHTS_SPOT_COUNT_OFF + 4]
			.try_into()
			.unwrap(),
	);
	let shadow_count = i32::from_le_bytes(
		scene_data[SCENE_LIGHTS_SHADOW_COUNT_OFF..SCENE_LIGHTS_SHADOW_COUNT_OFF + 4]
			.try_into()
			.unwrap(),
	);
	let has_local_lights = pt_count > 0 || spot_count > 0 || has_clustered_lights;
	let has_shadows = shadow_count > 0 && has_shadow_layout;
	let mut needed = vec![[false; 3]; materials.len()];
	for draw in draws {
		if !draw.camera_visible {
			continue;
		}
		let slot = if draw.is_blend {
			if peel_transparency {
				continue;
			}
			2
		} else if draw.cull_back {
			1
		} else {
			0
		};
		needed[draw.mat_index][slot] = true;
	}
	let mut feat_cache: HashMap<(u32, usize), Option<Arc<GraphicsPipeline>>> = HashMap::new();
	materials
		.iter()
		.enumerate()
		.map(|(idx, mat)| {
			let mut variants: [Option<Arc<GraphicsPipeline>>; 3] = [None, None, None];
			let base_flags = surface_feature_flags(
				&mat.material_data,
				has_world_gi,
				ibl_ready,
				has_local_lights,
				has_shadows,
			);
			if let Some(shader) = mat.shader.as_ref() {
				let gflags = graph_surface_feature_flags(base_flags, &shader.statements);
				let has_transmission = (gflags & (1u32 << 8)) != 0;
				for slot in 0..3 {
					if !needed[idx][slot] {
						continue;
					}
					let cull_back = slot == 1;
					let blend = slot == 2;
					let flags = if cull_back && !has_transmission {
						gflags | (1u32 << 13)
					} else {
						gflags
					};
					variants[slot] = handle.jit_admit_surface_graph(
						flags,
						&shader.statements,
						cull_back,
						use_mrt && !blend,
						blend,
						samples,
						scene_layout,
						pl,
					);
				}
				return variants;
			}
			for slot in 0..3 {
				if !needed[idx][slot] {
					continue;
				}
				let cull_back = slot == 1;
				let blend = slot == 2;
				let has_transmission = (base_flags & (1u32 << 8)) != 0;
				let flags = if cull_back && !has_transmission {
					base_flags | (1u32 << 13)
				} else {
					base_flags
				};
				variants[slot] = feat_cache
					.entry((flags, slot))
					.or_insert_with(|| {
						handle.jit_admit_surface_features(
							flags,
							cull_back,
							use_mrt && !blend,
							blend,
							samples,
							scene_layout,
							pl,
						)
					})
					.clone();
			}
			variants
		})
		.collect()
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn build_light_grid_pass(
	handle: &crate::runtime::RuntimeHandle,
	gfx: &mut GraphicsSlot,
	slot: usize,
	surface_descriptors: &crate::runtime::SurfaceDescriptorArena,
	light_grid: Option<&SceneLightGridPayload>,
	light_grid_descriptors: Option<&crate::runtime::SceneLightGridDescriptors>,
	light_grid_pipeline: Option<&ComputePipeline>,
	sh_zero: vk::Buffer,
) -> Result<Option<SceneLightGridPass>> {
	if let (Some(lg), Some(lgd), Some(lgp)) =
		(light_grid, light_grid_descriptors, light_grid_pipeline)
		&& lg.light_count > 0
	{
		write_slot_mesh_buffer(
			handle,
			&mut gfx.clustered_lights_buf,
			&lg.lights_bytes,
			vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT,
		)?;
		ensure_slot_device_mesh_buffer(
			handle,
			&mut gfx.cluster_grid_buf,
			CLUSTER_GRID_BYTES,
			vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT | vk::BufferUsageFlagBits::TRANSFER_DST_BIT,
		)?;
		ensure_slot_device_mesh_buffer(
			handle,
			&mut gfx.cluster_indices_buf,
			CLUSTER_INDICES_BYTES,
			vk::BufferUsageFlagBits::STORAGE_BUFFER_BIT,
		)?;
		let lights_raw = gfx
			.clustered_lights_buf
			.as_ref()
			.expect("clustered lights buf")
			.raw();
		let grid_raw = gfx
			.cluster_grid_buf
			.as_ref()
			.expect("cluster grid buf")
			.raw();
		let indices_raw = gfx
			.cluster_indices_buf
			.as_ref()
			.expect("cluster indices buf")
			.raw();
		let lights_size = lg.lights_bytes.len() as u64;
		let grid_size = CLUSTER_GRID_BYTES as u64;
		let indices_size = CLUSTER_INDICES_BYTES as u64;
		surface_descriptors.write_scene_light_grid(
			slot,
			lights_raw,
			lights_size,
			grid_raw,
			grid_size,
			indices_raw,
			indices_size,
		)?;
		let lg_set = lgd.write_slot(
			slot,
			lights_raw,
			lights_size,
			grid_raw,
			grid_size,
			indices_raw,
			indices_size,
		)?;
		Ok(Some(SceneLightGridPass {
			pipeline: lgp.raw(),
			pipeline_layout: lgp.layout(),
			descriptor_set: lg_set,
			grid_buffer: grid_raw,
			indices_buffer: indices_raw,
			push_data: lg.push_data,
		}))
	} else {
		surface_descriptors.write_scene_light_grid(slot, sh_zero, 64, sh_zero, 64, sh_zero, 64)?;
		Ok(None)
	}
}

/// Extract the `OA_SPECIALIZED_SURFACE_FLAGS` bitmask from a packed 288-byte
/// `MaterialParams` record plus scene-level World GI, split-sum IBL, local
/// light, and shadow-cascade flags.
fn surface_feature_flags(
	material_data: &[u8; MATERIAL_PARAMS_SIZE],
	has_world_gi: bool,
	ibl_ready: bool,
	has_local_lights: bool,
	has_shadows: bool,
) -> u32 {
	let u32_at = |off: usize| u32::from_le_bytes(material_data[off..off + 4].try_into().unwrap());
	let f32_at = |off: usize| f32::from_le_bytes(material_data[off..off + 4].try_into().unwrap());
	let inspection_mode = u32_at(60);
	let mode = (inspection_mode & 0xFF).min(7);
	let unlit = u32_at(88) != 0;
	let has_normal = (inspection_mode & (1 << 9)) != 0;
	let has_alpha_mask = (inspection_mode & (1 << 10)) != 0;
	let has_transmission = f32_at(96) > 0.0;
	let has_coat = f32_at(100) > 0.0;
	let has_aniso = f32_at(140) > 0.0;
	let has_sheen = f32_at(172) > 0.0;
	let has_sss = f32_at(188) > 0.0;
	mode
		| (u32::from(unlit) << 3)
		| (u32::from(has_normal) << 4)
		| (u32::from(has_coat) << 5)
		| (u32::from(has_sheen) << 6)
		| (u32::from(has_aniso) << 7)
		| (u32::from(has_transmission) << 8)
		| (u32::from(has_sss) << 9)
		| (u32::from(has_world_gi) << 10)
		| (u32::from(ibl_ready) << 11)
		| (u32::from(has_alpha_mask) << 12)
		| (u32::from(has_local_lights) << 14)
		| (u32::from(has_shadows) << 15)
}

/// Enable any optional PBR lobe feature bits driven dynamically by
/// `OA_MATERIAL_GRAPH` statements so specialized graph shaders dead-code
/// eliminate inactive lobes and `discard` paths without pruning live graph
/// assignments whose UBO scalar starts at zero.
fn graph_surface_feature_flags(base_flags: u32, statements: &str) -> u32 {
	let mut flags = base_flags;
	if statements.contains("oa_graph_normal") {
		flags |= 1u32 << 4;
	}
	if statements.contains("material.coat_weight") {
		flags |= 1u32 << 5;
	}
	if statements.contains("material.sheen_weight") {
		flags |= 1u32 << 6;
	}
	if statements.contains("material.specular_anisotropy") {
		flags |= 1u32 << 7;
	}
	if statements.contains("material.transmission") {
		flags |= 1u32 << 8;
	}
	if statements.contains("material.subsurface_weight") {
		flags |= 1u32 << 9;
	}
	flags
}

/// Whether mip step `step_in_batch` (1..=3) can fuse into the current 16×16 LDS
/// Hi-Z batch without its odd border texel crossing a workgroup boundary.
fn can_fuse_hiz_mip(prev_w: u32, prev_h: u32, step_in_batch: u32) -> bool {
	let wg_span = 16u32 >> (step_in_batch - 1);
	let ok_axis = |len: u32| -> bool {
		if len <= 1 || (len & 1) == 0 {
			true
		} else {
			len >= 3 && ((len - 3) / wg_span == (len - 1) / wg_span)
		}
	};
	ok_axis(prev_w) && ok_axis(prev_h)
}

/// Partition the Hi-Z mip pyramid into 1..=4 mip LDS single-pass batches.
fn build_hiz_batches(
	hd: &crate::runtime::SceneHizDescriptors,
	slot: usize,
	scene_dims: [u32; 2],
	hiz_dims: [u32; 2],
	depth_view: vk::ImageView,
	mip_views: &[vk::ImageView],
	need_writes: bool,
) -> Result<Vec<SceneHizMipStep>> {
	let total_mips = mip_views.len();
	let mut steps = Vec::with_capacity(total_mips.div_ceil(4) + 1);
	let mut mip = 0usize;
	let mut batch = 0usize;
	while mip < total_mips {
		let (sw, sh, src_view, src_layout) = if mip == 0 {
			(
				scene_dims[0],
				scene_dims[1],
				depth_view,
				vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
			)
		} else {
			(
				(hiz_dims[0] >> (mip - 1)).max(1),
				(hiz_dims[1] >> (mip - 1)).max(1),
				mip_views[mip - 1],
				vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
			)
		};
		let dw = (hiz_dims[0] >> mip).max(1);
		let dh = (hiz_dims[1] >> mip).max(1);
		let mut count = 1usize;
		let mut prev_w = dw;
		let mut prev_h = dh;
		while count < 4 && mip + count < total_mips {
			if !can_fuse_hiz_mip(prev_w, prev_h, count as u32) {
				break;
			}
			prev_w = (prev_w >> 1).max(1);
			prev_h = (prev_h >> 1).max(1);
			count += 1;
		}
		let dst_views = [
			mip_views[mip],
			mip_views[(mip + 1).min(total_mips - 1)],
			mip_views[(mip + 2).min(total_mips - 1)],
			mip_views[(mip + 3).min(total_mips - 1)],
		];
		let set = if need_writes {
			hd.write_batch(slot, batch, src_view, src_layout, dst_views)?
		} else {
			hd.set_for(slot, batch)?
		};
		steps.push(SceneHizMipStep {
			descriptor_set: set,
			base_mip: mip as u32,
			mip_count: count as u32,
			src_width: sw,
			src_height: sh,
			dst_width: dw,
			dst_height: dh,
		});
		mip += count;
		batch += 1;
	}
	Ok(steps)
}
