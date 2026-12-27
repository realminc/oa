use super::*;

use crate::{Error, Event, Result};

use super::super::Texture;

// ── impl RenderFrame ──────────────────────────────────────────────────────────

impl RenderFrame {
	/// Borrow the color target texture for this frame.
	pub const fn color(&self) -> &Texture {
		&self.texture
	}

	/// Return the exact producer completion event for this target.
	pub const fn producer(&self) -> &Event {
		&self.producer
	}

	/// Return the target width in pixels.
	pub fn width(&self) -> usize {
		self.texture.width()
	}

	/// Return the target height in pixels.
	pub fn height(&self) -> usize {
		self.texture.height()
	}

	/// True when the GPU instanced 3D overlay pass already rendered into this
	/// frame's color attachment.
	pub const fn has_gpu_overlay(&self) -> bool {
		self.has_gpu_overlay
	}

	/// Non-blocking O(1) GPU `R32_UINT` pick lookup at normalized viewport UV
	/// `(u, v)` in `[0, 1]`. Returns `Ok(None)` when the pick buffer was not
	/// enabled for this frame or the GPU producer has not completed yet;
	/// `Ok(Some(hit))` when the GPU pick buffer answered directly.
	pub fn try_pick_node_at(&self, u: f32, v: f32) -> Result<Option<Option<usize>>> {
		if !self.is_graphics || !self.producer.is_complete()? {
			return Ok(None);
		}
		let Some(state) = self.state.upgrade() else {
			return Ok(None);
		};
		let state = state.borrow();
		let Some(slot) = state.slots.get(self.slot) else {
			return Ok(None);
		};
		if slot.generation != self.generation {
			return Ok(None);
		}
		let Some(pick) = slot.graphics.as_ref().and_then(|g| g.target.pick()) else {
			return Ok(None);
		};
		if !pick.has_data {
			return Ok(None);
		}
		Ok(Some(pick.read_id_at(u, v)?))
	}

	/// Non-blocking GPU `R32_UINT` box-pick scan over normalized viewport rect
	/// `[u0, v0]..=[u1, v1]`. Returns `Ok(None)` when unavailable/in-flight.
	pub fn try_pick_nodes_in_rect(
		&self,
		u0: f32,
		v0: f32,
		u1: f32,
		v1: f32,
	) -> Result<Option<Vec<usize>>> {
		if !self.is_graphics || !self.producer.is_complete()? {
			return Ok(None);
		}
		let Some(state) = self.state.upgrade() else {
			return Ok(None);
		};
		let state = state.borrow();
		let Some(slot) = state.slots.get(self.slot) else {
			return Ok(None);
		};
		if slot.generation != self.generation {
			return Ok(None);
		}
		let Some(pick) = slot.graphics.as_ref().and_then(|g| g.target.pick()) else {
			return Ok(None);
		};
		if !pick.has_data {
			return Ok(None);
		}
		Ok(Some(pick.read_ids_in_rect(u0, v0, u1, v1)?))
	}

	/// Wait for this frame's GPU producer and read the picked scene node index
	/// at normalized viewport UV `(u, v)` from the `R32_UINT` pick buffer.
	pub fn pick_node_at(&self, u: f32, v: f32) -> Result<Option<usize>> {
		self.producer.wait()?;
		self
			.try_pick_node_at(u, v)?
			.ok_or_else(|| Error::failed_precondition("GPU pick buffer was not enabled for this frame"))
	}

	/// Wait for this frame's GPU producer and collect all unique visible scene
	/// node indices inside normalized viewport rect `[u0, v0]..=[u1, v1]`.
	pub fn pick_nodes_in_rect(&self, u0: f32, v0: f32, u1: f32, v1: f32) -> Result<Vec<usize>> {
		self.producer.wait()?;
		self
			.try_pick_nodes_in_rect(u0, v0, u1, v1)?
			.ok_or_else(|| Error::failed_precondition("GPU pick buffer was not enabled for this frame"))
	}

	/// Explicitly wait and read back RGBA8 pixels, releasing the ring slot.
	pub fn consume_readback(mut self) -> Result<Vec<u8>> {
		let result = if self.is_graphics {
			self.producer.wait()?;
			if let Some(state) = self.state.upgrade() {
				let state = state.borrow();
				let target = &state.slots[self.slot]
					.graphics
					.as_ref()
					.ok_or_else(|| Error::failed_precondition("render::RenderFrame graphics slot missing"))?
					.target;
				if target.has_color_readback() {
					target.read_color_rgba8()
				} else {
					self.texture.runtime().readback_render_target_color(target)
				}
			} else {
				Err(Error::failed_precondition(
					"render::RenderFrame renderer has been dropped",
				))
			}
		} else {
			self.producer.wait()?;
			self.texture.read_rgba8()
		};
		if result.is_ok() {
			self.release_completed();
		} else {
			self.do_release();
		}
		self.released = true;
		result
	}

	/// Explicitly abandon this target without waiting.
	pub fn abandon(mut self) {
		self.do_release();
		self.released = true;
	}

	pub(crate) fn do_release(&self) {
		if let Some(state) = self.state.upgrade() {
			let mut state = state.borrow_mut();
			if let Some(slot) = state.slots.get_mut(self.slot)
				&& slot.generation == self.generation
				&& !matches!(&slot.state, SlotState::Submitted(event) if event.follows_or_equals(&self.producer))
			{
				slot.state = SlotState::Submitted(self.producer.clone());
			}
		}
	}

	pub(crate) fn release_completed(&self) {
		if let Some(state) = self.state.upgrade() {
			let mut state = state.borrow_mut();
			// The strong-count gate only applies to render-target frames: their
			// `texture` is a slot alias, so an extra clone means a live external
			// retainer must keep the slot. Texture-source frames carry the
			// caller's own buffer-backed texture — the caller's binding is not
			// a slot retainer and always keeps the count above one.
			if let Some(slot) = state.slots.get_mut(self.slot)
				&& slot.generation == self.generation
				&& (!self.is_graphics || self.texture.lease_strong_count() == 1)
				&& matches!(&slot.state, SlotState::Submitted(event) if matches!(event.is_complete(), Ok(true)))
			{
				slot.state = SlotState::Free;
				slot.sampled_images.clear();
				slot.env_prefiltered = None;
				slot.scene_mesh = None;
				slot.texture_lease = None;
			}
		}
	}
}

impl Drop for RenderFrame {
	fn drop(&mut self) {
		if !self.released {
			self.do_release();
		}
	}
}
