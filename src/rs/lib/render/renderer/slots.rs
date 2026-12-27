use super::*;

use crate::{
	Error, Result,
	runtime::{MeshBuffer, RuntimeHandle},
};

use super::super::MeshData;

impl<'runtime> Renderer<'runtime> {
	pub fn cancel_frame(&self) -> Result<()> {
		let building = self
			.state
			.borrow_mut()
			.building
			.take()
			.ok_or_else(|| Error::failed_precondition("render::Renderer has no frame in progress"))?;
		self.release_slot(building.slot, building.generation);
		Ok(())
	}

	/// Recycle submitted slots whose exact producer event has completed.
	pub fn collect(&self) -> Result<usize> {
		let mut state = self.state.borrow_mut();
		state
			.retired_targets
			.retain(|(lease, _)| lease.strong_count() > 0);
		let mut released = 0;
		for slot in &mut state.slots {
			if let SlotState::Submitted(event) = &slot.state
				&& event.is_complete()?
				&& slot
					.texture_lease
					.as_ref()
					.is_none_or(|lease| lease.strong_count() == 0)
			{
				slot.state = SlotState::Free;
				slot.sampled_images.clear();
				slot.env_prefiltered = None;
				slot.scene_mesh = None;
				slot.texture_lease = None;
				released += 1;
			}
		}
		Ok(released)
	}

	#[cfg(feature = "viewer")]
	pub(crate) fn has_free_target(&self) -> bool {
		self
			.state
			.borrow()
			.slots
			.iter()
			.any(|slot| matches!(slot.state, SlotState::Free))
	}

	/// Wait for outstanding submitted frames and permanently close the session.
	pub fn close(&self) -> Result<()> {
		let events = {
			let mut state = self.state.borrow_mut();
			if state.closed {
				return Ok(());
			}
			if state.building.is_some() {
				return Err(Error::failed_precondition(
					"render::Renderer cannot close with a frame in progress; submit or cancel it",
				));
			}
			state.closed = true;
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
		self.collect()?;
		Ok(())
	}

	// ── Private helpers ───────────────────────────────────────────────────────

	pub(crate) fn require_graphics(&self, path: &str) -> Result<()> {
		if self.state.borrow().pipeline.is_none() {
			Err(Error::failed_precondition(format!(
				"render::Renderer {path} path requires a graphics-capable Runtime and non-zero \
				 max_vertex_count/max_index_count in RendererConfig",
			)))
		} else {
			Ok(())
		}
	}

	pub(crate) fn validate_mesh_capacity(&self, mesh: &MeshData) -> Result<()> {
		if mesh.vertices.is_empty() || mesh.indices.is_empty() || !mesh.indices.len().is_multiple_of(3)
		{
			return Err(Error::invalid_argument(
				"render::Renderer requires a non-empty indexed triangle-list mesh",
			));
		}
		self.validate_mesh_counts(mesh.vertices.len(), mesh.indices.len())
	}

	pub(crate) fn validate_mesh_counts(&self, vertices: usize, indices: usize) -> Result<()> {
		if vertices > self.config.max_vertex_count as usize {
			return Err(Error::resource_exhausted(
				"render::Renderer mesh vertex count exceeds max_vertex_count",
			));
		}
		if indices > self.config.max_index_count as usize {
			return Err(Error::resource_exhausted(
				"render::Renderer mesh index count exceeds max_index_count",
			));
		}
		Ok(())
	}

	pub(crate) fn write_mesh_to_slot(&self, slot_idx: usize, mesh: &MeshData) -> Result<()> {
		let vbytes = mesh_vertex_bytes(mesh);
		let ibytes: Vec<u8> = mesh.indices.iter().flat_map(|i| i.to_le_bytes()).collect();
		self.write_packed_mesh(slot_idx, &vbytes, &ibytes)
	}

	pub(crate) fn write_packed_mesh(
		&self,
		slot_idx: usize,
		vertices: &[u8],
		indices: &[u8],
	) -> Result<()> {
		let mut state = self.state.borrow_mut();
		let gfx = state.slots[slot_idx]
			.graphics
			.as_mut()
			.expect("mesh slot has graphics");
		let runtime = self.runtime.handle();
		write_slot_mesh_buffer(
			&runtime,
			&mut gfx.vertex_buf,
			vertices,
			vk::BufferUsageFlagBits::VERTEX_BUFFER_BIT,
		)?;
		write_slot_mesh_buffer(
			&runtime,
			&mut gfx.index_buf,
			indices,
			vk::BufferUsageFlagBits::INDEX_BUFFER_BIT,
		)
	}

	/// Resolve a graphics `BuildingSource` to the raw Vulkan handles and push
	/// bytes needed by `record_and_submit_mesh_frame`.
	///
	/// Returns owned push bytes so the `RendererState` borrow can be released
	/// before the bytes are passed to `record_and_submit_mesh_frame`.
	pub(crate) fn resolve_graphics_source(
		&self,
		state: &RendererState,
		slot: usize,
		source: &BuildingSource,
	) -> Result<DrawParams> {
		match source {
			BuildingSource::Mesh {
				index_count,
				push_data,
			} => {
				let p = state.pipeline.as_ref().expect("vcl pipeline live");
				Ok((
					*index_count,
					push_data.to_vec(),
					vk::ShaderStageFlagBits::VERTEX_BIT,
					p.raw(),
					p.layout(),
					Vec::new(),
				))
			}
			BuildingSource::FlatColor {
				index_count,
				push_data,
			} => {
				let p = state
					.flat_color_pipeline
					.as_ref()
					.ok_or_else(|| Error::failed_precondition("flat-color pipeline unavailable"))?;
				Ok((
					*index_count,
					push_data.to_vec(),
					vk::ShaderStageFlagBits::VERTEX_BIT | vk::ShaderStageFlagBits::FRAGMENT_BIT,
					p.raw(),
					p.layout(),
					Vec::new(),
				))
			}
			BuildingSource::Unlit {
				index_count,
				push_data,
				texture,
			} => {
				let p = state
					.unlit_pipeline
					.as_ref()
					.ok_or_else(|| Error::failed_precondition("unlit pipeline unavailable"))?;
				let descriptors = state
					.unlit_descriptors
					.as_ref()
					.ok_or_else(|| Error::failed_precondition("unlit descriptor arena unavailable"))?;
				let set = descriptors.write_sampled_image(slot, texture.view())?;
				Ok((
					*index_count,
					push_data.to_vec(),
					vk::ShaderStageFlagBits::VERTEX_BIT | vk::ShaderStageFlagBits::FRAGMENT_BIT,
					p.raw(),
					p.layout(),
					vec![set],
				))
			}
			BuildingSource::CanvasGrid { push_data } => {
				let p = state
					.canvas_grid_pipeline
					.as_ref()
					.ok_or_else(|| Error::failed_precondition("canvas-grid pipeline unavailable"))?;
				Ok((
					3,
					push_data.to_vec(),
					vk::ShaderStageFlagBits::FRAGMENT_BIT,
					p.raw(),
					p.layout(),
					Vec::new(),
				))
			}
			BuildingSource::Surface { .. } => {
				unreachable!("Surface source handled in the Surface match arm")
			}
			BuildingSource::Texture(_) => {
				unreachable!("Texture source handled before resolve_graphics_source")
			}
		}
	}

	pub(crate) fn acquire_free_slot(&self) -> Result<(usize, u64)> {
		let scene_fp = self.state.borrow().exposure_scene_fp.get();
		self
			.acquire_free_slot_with_meter(false, scene_fp)
			.map(|(idx, generation, _)| (idx, generation))
	}

	pub(crate) fn acquire_free_slot_with_meter(
		&self,
		wants_meter: bool,
		scene_fp: u64,
	) -> Result<(usize, u64, bool)> {
		let mut state = self.state.borrow_mut();
		let idx = state.free_slot_index()?;
		let dome_fill = state.frame_dome_fill.get();
		// The retiring slot's mip was rendered under the dome conditions
		// of its own begin_scene. When the environment changed since —
		// kind, intensity, Show Dome — the metered mean and the EMA it
		// feeds describe the old lighting, so discard the read and let
		// the analytic estimate drive this frame instead. A scene-content
		// fingerprint change means the same for the GPU adaptation state:
		// the previous scene's adapted luminance must not blend in.
		let env_changed = state.meter_dome_fill.replace(dome_fill) != dome_fill
			|| state.exposure_scene_fp.replace(scene_fp) != scene_fp;
		if env_changed {
			state.frame_mean_luminance.set(0.0);
		}
		let exposure_gpu_active = state.exposure_gpu_active.get();
		let entry = &mut state.slots[idx];
		entry.generation = entry.generation.checked_add(1).ok_or_else(|| {
			Error::resource_exhausted("render::Renderer target generation space is exhausted")
		})?;
		let generation = entry.generation;
		entry.sampled_images.clear();
		entry.env_prefiltered = None;
		entry.scene_mesh = None;
		entry.texture_lease = None;
		entry.state = SlotState::Building;
		let had_meter = std::mem::replace(&mut entry.meter_valid, false);
		let cpu_meter_mean = if wants_meter
			&& had_meter
			&& !env_changed
			&& !exposure_gpu_active
			&& let Some(graphics) = entry.graphics.as_ref()
			&& graphics.target.meter_region().is_some()
			&& let Ok(texels) = graphics.target.read_meter_rgba16f()
		{
			meter_mean_luminance(&texels, dome_fill)
		} else {
			None
		};
		let meter_mean = if wants_meter && !env_changed && exposure_gpu_active {
			if let Some(buf) = state.exposure_state_buf.as_ref() {
				let mut raw = [0u8; 16];
				if buf.read_prefix(&mut raw).is_ok() {
					let resolved = f32::from_le_bytes(raw[0..4].try_into().unwrap());
					let adapted = f32::from_le_bytes(raw[4..8].try_into().unwrap());
					if resolved.is_finite() && resolved > 0.0 {
						state.resolved_exposure.set(resolved);
					}
					(adapted.is_finite() && adapted > 0.0).then_some(adapted)
				} else {
					None
				}
			} else {
				None
			}
		} else {
			cpu_meter_mean
		};
		if let Some(mean) = meter_mean {
			if exposure_gpu_active {
				// GPU `scene_exposure_adapt` already applied the log-space EMA;
				// mirror its adapted luminance directly without double-smoothing.
				state.frame_mean_luminance.set(mean);
			} else {
				// The measured mean feeds back through the exposure-scaled
				// clear/unlit content of the next frame; a log-space half-blend
				// keeps the meter convergent (UE-style gradual adaptation)
				// instead of alternating between two measured means.
				let prev = state.frame_mean_luminance.get();
				state
					.frame_mean_luminance
					.set(if prev > 0.0 && (prev - mean).abs() > prev * 1e-6 {
						(0.5 * (prev.ln() + mean.ln())).exp()
					} else {
						mean
					});
			}
		}
		Ok((idx, generation, env_changed))
	}

	pub(crate) fn release_slot(&self, slot: usize, generation: u64) {
		let mut state = self.state.borrow_mut();
		if let Some(entry) = state.slots.get_mut(slot)
			&& entry.generation == generation
		{
			entry.state = SlotState::Free;
			entry.sampled_images.clear();
			entry.env_prefiltered = None;
			entry.scene_mesh = None;
			entry.texture_lease = None;
		}
	}
}

pub(crate) fn write_slot_mesh_buffer(
	runtime: &RuntimeHandle,
	slot: &mut Option<MeshBuffer>,
	data: &[u8],
	usage: vk::BufferUsageFlags,
) -> Result<()> {
	ensure_slot_mesh_buffer(runtime, slot, data.len(), usage)?;
	if !data.is_empty() {
		slot
			.as_ref()
			.expect("slot mesh buffer allocated")
			.write_and_flush(data)?;
	}
	Ok(())
}

/// Grow `slot` to hold `capacity` bytes without writing; the device fills it.
pub(crate) fn ensure_slot_mesh_buffer(
	runtime: &RuntimeHandle,
	slot: &mut Option<MeshBuffer>,
	capacity: usize,
	usage: vk::BufferUsageFlags,
) -> Result<()> {
	let capacity = capacity.max(4);
	if slot
		.as_ref()
		.is_none_or(|buffer| buffer.capacity < capacity)
	{
		*slot = Some(runtime.allocate_mesh_buffer(capacity, usage)?);
	}
	Ok(())
}

pub(crate) fn ensure_slot_device_mesh_buffer(
	runtime: &RuntimeHandle,
	slot: &mut Option<MeshBuffer>,
	capacity: usize,
	usage: vk::BufferUsageFlags,
) -> Result<bool> {
	let capacity = capacity.max(4);
	if slot
		.as_ref()
		.is_none_or(|buffer| buffer.capacity < capacity)
	{
		*slot = Some(runtime.allocate_device_local_mesh_buffer(capacity, usage)?);
		return Ok(true);
	}
	Ok(false)
}
