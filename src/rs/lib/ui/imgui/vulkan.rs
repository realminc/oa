//! Indexed rendering adapted from Dear ImGui v1.92.8-docking
//! `backends/imgui_impl_vulkan.cpp`. The OA compositor retains geometry
//! and image bindings through the consuming submission.

use std::rc::Rc;

use crate::{
	Error, Result, Texture,
	imgui::{Display, DrawList, Rect, TextureId},
	ui::{PixelRect, Ui, command::UiCmd},
};

impl Ui<'_> {
	/// Append an indexed list with frame-local texture bindings. Resolve all
	/// visible draws and fill both uploads before publishing any commands.
	pub(crate) fn imgui_draw<'texture>(
		&mut self,
		(display, draw): (Display, &DrawList),
		resolve: impl Fn(TextureId) -> Option<(&'texture Texture, bool)>,
	) -> Result<()> {
		let state = self
			.state
			.as_mut()
			.ok_or_else(|| Error::failed_precondition("Ui is closed"))?;
		if draw.commands.is_empty() {
			return Ok(());
		}
		const MAX_GEOMETRY_BYTES: usize = 16 * 1024 * 1024;
		const MAX_COMMANDS: usize = 4096;
		let vertex_bytes = draw.vertices.len().saturating_mul(20);
		let index_bytes = draw.indices.len().saturating_mul(2);
		if vertex_bytes.saturating_add(index_bytes) > MAX_GEOMETRY_BYTES
			|| draw.commands.len() > MAX_COMMANDS
		{
			return Err(Error::resource_exhausted(
				"ImGui draw list exceeds the upload budget",
			));
		}

		let extent = [state.compose.width, state.compose.height];
		let mut transform = [0.0; 4];
		for axis in 0..2 {
			let framebuffer = display.size[axis] * display.framebuffer_scale[axis];
			if !framebuffer.is_finite()
				|| framebuffer.trunc() != extent[axis] as f32
				|| display.size[axis] <= 0.0
			{
				return Err(Error::invalid_argument(
					"ImGui display does not match the compose extent",
				));
			}
			let scale = 2.0 / display.size[axis];
			transform[axis] = scale;
			transform[2 + axis] = -1.0 - display.origin[axis] * scale;
		}
		if transform.iter().any(|value| !value.is_finite()) {
			return Err(Error::invalid_argument(
				"non-finite ImGui display transform",
			));
		}

		let mut draws = Vec::new();
		for cmd in &draw.commands {
			let Some(clip) = scissor(display, extent, cmd.clip)? else {
				continue;
			};
			let first = cmd.first_index as usize;
			let base = cmd.vertex_offset as usize;
			let indices = first
				.checked_add(cmd.count as usize)
				.and_then(|end| draw.indices.get(first..end));
			let remaining_vertices = draw.vertices.len().saturating_sub(base);
			if cmd.count == 0
				|| !cmd.count.is_multiple_of(3)
				|| indices.is_none_or(|indices| {
					indices
						.iter()
						.any(|&index| usize::from(index) >= remaining_vertices)
				}) {
				return Err(Error::invalid_argument(
					"ImGui draw indices exceed the uploaded geometry",
				));
			}
			let (texture, premultiplied) =
				resolve(cmd.texture).ok_or_else(|| Error::invalid_argument("unbound ImGui texture ID"))?;
			let view = Self::sampled_view(&state.runtime, texture)?;
			draws.push((cmd, clip, texture, premultiplied, view));
		}
		if draws.is_empty() {
			return Ok(());
		}

		let mut vertices = Vec::with_capacity(vertex_bytes);
		for vertex in &draw.vertices {
			for component in vertex.position.into_iter().chain(vertex.uv) {
				if !component.is_finite() {
					return Err(Error::invalid_argument("non-finite ImGui vertex"));
				}
				vertices.extend_from_slice(&component.to_ne_bytes());
			}
			vertices.extend_from_slice(&vertex.color.to_le_bytes());
		}
		let mut indices = Vec::with_capacity(index_bytes);
		for index in &draw.indices {
			indices.extend_from_slice(&index.to_ne_bytes());
		}

		let vertex_buffer = state
			.runtime
			.allocate_mesh_buffer(vertices.len(), vk::BufferUsageFlagBits::VERTEX_BUFFER_BIT)?;
		let index_buffer = state
			.runtime
			.allocate_mesh_buffer(indices.len(), vk::BufferUsageFlagBits::INDEX_BUFFER_BIT)?;
		vertex_buffer.write_and_flush(&vertices)?;
		index_buffer.write_and_flush(&indices)?;

		for (cmd, clip, texture, premultiplied, view) in draws {
			let mut push = [0_u8; 20];
			for (word, component) in push.as_chunks_mut::<4>().0.iter_mut().zip(transform) {
				*word = component.to_ne_bytes();
			}
			push[16..].copy_from_slice(&u32::from(premultiplied).to_ne_bytes());
			state.cmds.push(UiCmd::ImGui {
				vertex_buffer: vertex_buffer.raw(),
				index_buffer: index_buffer.raw(),
				view,
				clip,
				first_index: cmd.first_index,
				vertex_offset: cmd.vertex_offset as i32,
				count: cmd.count,
				push,
			});
			state.frame_textures.push(texture.clone());
		}
		state
			.frame_geometry
			.extend([Rc::new(vertex_buffer), Rc::new(index_buffer)]);
		Ok(())
	}
}

fn scissor(display: Display, extent: [u32; 2], rect: Rect) -> Result<Option<PixelRect>> {
	let mut offset = [0; 2];
	let mut size = [0; 2];
	for axis in 0..2 {
		let convert = |edge: f32| (edge - display.origin[axis]) * display.framebuffer_scale[axis];
		let min = convert(rect.min[axis]);
		let max = convert(rect.max[axis]);
		if !min.is_finite() || !max.is_finite() {
			return Err(Error::invalid_argument("non-finite ImGui clip rectangle"));
		}
		let min = min.max(0.0);
		let max = max.min(extent[axis] as f32);
		if max - min < 1.0 {
			return Ok(None);
		}
		offset[axis] = min as i32;
		size[axis] = (max - min) as u32;
	}
	Ok(Some(PixelRect::new(offset[0], offset[1], size[0], size[1])))
}
