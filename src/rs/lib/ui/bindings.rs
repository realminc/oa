//! Per-command descriptor bindings for the raster compositor.
//!
//! Each command's set binds its source buffers in literal `heap[k]` order —
//! the raster shaders index slots directly, so no command remapping is
//! required. The presentation slot or exact readback completion retains the
//! allocation.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use crate::runtime::UiLayouts;
use crate::{Error, Result};

/// Reusable Vulkan descriptor pool for UI frame bindings.
///
/// While an in-flight presentation frame retains `UiFrameBindings`, this pool's
/// `Rc::strong_count` is `> 1`. Once the presentation fence retires that frame,
/// the count returns to `1` (held only by `UiState::descriptor_pools`) and the
/// pool is safe to reset via `vkResetDescriptorPool` and reuse without any
/// per-frame `vkCreateDescriptorPool`/`vkDestroyDescriptorPool` churn.
pub(crate) struct UiDescriptorPool {
	device: Arc<vk::Device>,
	_runtime: crate::runtime::RuntimeHandle,
	pool: vk::DescriptorPool,
	max_sets: u32,
	max_buffers: u32,
	max_images: u32,
}

impl UiDescriptorPool {
	fn create(
		runtime: &crate::runtime::RuntimeHandle,
		max_sets: u32,
		max_buffers: u32,
		max_images: u32,
	) -> Result<Self> {
		let device = runtime.raw_device();
		let mut sizes = Vec::new();
		if max_buffers != 0 {
			sizes.push(
				vk::DescriptorPoolSize::new()
					.set_type(vk::DescriptorType::STORAGE_BUFFER)
					.set_descriptor_count(max_buffers),
			);
		}
		if max_images != 0 {
			sizes.push(
				vk::DescriptorPoolSize::new()
					.set_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
					.set_descriptor_count(max_images),
			);
		}
		// SAFETY: sizes cover all per-command layouts; sets are reset as a whole pool.
		let pool = unsafe {
			device.create_descriptor_pool(
				&(vk::DescriptorPoolCreateInfo::new())
					.set_max_sets(max_sets.max(1))
					.set_pool_sizes(&sizes)
					.map_err(Error::from)?,
				None,
			)
		}
		.map_err(|e| Error::backend_failure("Vulkan", "UI raster descriptor pool", e))?;
		Ok(Self {
			device,
			_runtime: runtime.clone(),
			pool,
			max_sets,
			max_buffers,
			max_images,
		})
	}
}

impl Drop for UiDescriptorPool {
	fn drop(&mut self) {
		// SAFETY: exact presentation/readback completion precedes final owner release.
		let _ = unsafe { self.device.destroy_descriptor_pool(self.pool, None) };
	}
}

/// Immutable per-command descriptor sets for one composition.
///
/// Each command's set binds its source buffers in literal `heap[k]` order —
/// the raster shaders index slots directly, so no command remapping is
/// required. The presentation slot or exact readback completion retains this
/// allocation.
pub(crate) struct UiFrameBindings {
	_pool: Rc<UiDescriptorPool>,
	pub(crate) sets: Vec<vk::DescriptorSet>,
	pub(crate) layouts: Vec<vk::PipelineLayout>,
}

/// One command's descriptor payload — literal `heap[N]` storage buffers or
/// the blit's single combined image sampler.
enum CmdBinding {
	Buffers(Vec<vk::DescriptorBufferInfo>),
	Image {
		view: vk::ImageView,
		sampler: vk::Sampler,
	},
}

impl UiFrameBindings {
	pub(crate) fn new(
		runtime: &crate::runtime::RuntimeHandle,
		layouts: &UiLayouts,
		pool_cache: &RefCell<Vec<Rc<UiDescriptorPool>>>,
		commands: &[super::command::UiCmd],
		resolve: impl Fn(u32) -> Result<vk::DescriptorBufferInfo>,
	) -> Result<Self> {
		use super::command::UiCmd;
		let device = runtime.raw_device();
		let mut bindings = Vec::with_capacity(commands.len());
		for command in commands {
			let indices: Vec<u32> = match command {
				#[cfg(feature = "viewer")]
				UiCmd::ImGui { view, .. } => {
					bindings.push(CmdBinding::Image {
						view: *view,
						sampler: layouts.samplers[1],
					});
					continue;
				}
				UiCmd::BlitRgba { view, linear, .. } => {
					bindings.push(CmdBinding::Image {
						view: *view,
						sampler: layouts.samplers[usize::from(*linear)],
					});
					continue;
				}
				UiCmd::BlitPlanar {
					r_idx,
					g_idx,
					b_idx,
					a_idx,
					..
				} => {
					// The fragment reads slots 0..4 literally; absent channels
					// bind the R plane and are never read.
					let resolve_slot = |index: u32| if index == u32::MAX { *r_idx } else { index };
					vec![
						resolve_slot(*r_idx),
						resolve_slot(*g_idx),
						resolve_slot(*b_idx),
						resolve_slot(*a_idx),
					]
				}
				UiCmd::PlotLine { values_idx, .. }
				| UiCmd::Waveform { values_idx, .. }
				| UiCmd::Heatmap { values_idx, .. } => vec![*values_idx],
				UiCmd::BlitYuv { planes_idx, .. } => vec![*planes_idx],
				UiCmd::Glyphs {
					glyph_idx,
					atlas_idx,
					..
				} => vec![*glyph_idx, *atlas_idx],
				UiCmd::RectOutlines { rect_idx, .. } => vec![*rect_idx],
				_ => Vec::new(),
			};
			bindings.push(CmdBinding::Buffers(
				indices
					.into_iter()
					.map(&resolve)
					.collect::<Result<Vec<_>>>()?,
			));
		}
		let count = u32::try_from(commands.len())
			.map_err(|_| Error::resource_exhausted("too many UI commands"))?;
		let mut buffer_count = 0_u32;
		let mut image_count = 0_u32;
		for binding in &bindings {
			match binding {
				CmdBinding::Buffers(buffers) => {
					buffer_count = buffer_count
						.checked_add(buffers.len() as u32)
						.ok_or_else(|| Error::resource_exhausted("UI descriptor count overflow"))?;
				}
				CmdBinding::Image { .. } => {
					image_count = image_count
						.checked_add(1)
						.ok_or_else(|| Error::resource_exhausted("UI descriptor count overflow"))?;
				}
			}
		}
		let needed_sets = count.max(1);
		let pool_rc = {
			let mut cache = pool_cache.borrow_mut();
			if let Some(existing) = cache.iter().find(|entry| {
				Rc::strong_count(entry) == 1
					&& entry.max_sets >= needed_sets
					&& entry.max_buffers >= buffer_count
					&& entry.max_images >= image_count
			}) {
				// SAFETY: `strong_count == 1` proves no in-flight presentation
				// or readback frame still references any descriptor set from this pool.
				unsafe {
					device
						.reset_descriptor_pool(existing.pool, vk::DescriptorPoolResetFlags::empty())
						.map_err(|e| Error::backend_failure("Vulkan", "UI raster descriptor pool reset", e))?;
				}
				Rc::clone(existing)
			} else {
				let cap_sets = needed_sets.max(16).next_power_of_two();
				let cap_buffers = if buffer_count == 0 {
					16
				} else {
					buffer_count.max(16).next_power_of_two()
				};
				let cap_images = if image_count == 0 {
					16
				} else {
					image_count.max(16).next_power_of_two()
				};
				let fresh = Rc::new(UiDescriptorPool::create(
					runtime,
					cap_sets,
					cap_buffers,
					cap_images,
				)?);
				// Keep pool cache bounded by retiring one unused undersized pool.
				if cache.len() >= 16
					&& let Some(evict) = cache.iter().position(|entry| Rc::strong_count(entry) == 1)
				{
					cache.remove(evict);
				}
				cache.push(Rc::clone(&fresh));
				fresh
			}
		};
		let pool = pool_rc.pool;
		let mut result = Self {
			_pool: pool_rc,
			sets: Vec::new(),
			layouts: bindings
				.iter()
				.map(|binding| match binding {
					CmdBinding::Buffers(buffers) => layouts.pipelines[buffers.len()],
					CmdBinding::Image { .. } => layouts.blit_pipeline,
				})
				.collect(),
		};
		if count == 0 {
			return Ok(result);
		}
		let descriptors: Vec<_> = bindings
			.iter()
			.map(|binding| match binding {
				CmdBinding::Buffers(buffers) => layouts.descriptors[buffers.len()],
				CmdBinding::Image { .. } => layouts.blit_descriptors,
			})
			.collect();
		let mut sets = vec![vk::DescriptorSet::default(); descriptors.len()];
		// SAFETY: layouts belong to device and the new pool has exact capacity.
		unsafe {
			device.allocate_descriptor_sets(
				&vk::DescriptorSetAllocateInfo::new()
					.set_descriptor_pool(pool)
					.set_set_layouts(&descriptors)
					.map_err(Error::from)?,
				&mut sets,
			)
		}
		.map_err(|e| Error::backend_failure("Vulkan", "UI raster descriptor allocation", e))?;
		result.sets = sets;
		// Batch all per-command descriptor writes into one `vkUpdateDescriptorSets` call.
		let image_infos: Vec<Option<vk::DescriptorImageInfo>> = bindings
			.iter()
			.map(|binding| match binding {
				CmdBinding::Image { view, sampler } => Some(
					vk::DescriptorImageInfo::new()
						.set_sampler(*sampler)
						.set_image_view(*view)
						.set_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
				),
				CmdBinding::Buffers(_) => None,
			})
			.collect();
		let mut writes = Vec::with_capacity(result.sets.len());
		for ((&set, binding), image_info) in result.sets.iter().zip(&bindings).zip(&image_infos) {
			match binding {
				CmdBinding::Buffers(buffers) => {
					if buffers.is_empty() {
						continue;
					}
					writes.push(
						vk::WriteDescriptorSet::new()
							.set_dst_set(set)
							.set_dst_binding(0)
							.set_descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
							.set_buffer_info(buffers)
							.map_err(Error::from)?,
					);
				}
				CmdBinding::Image { .. } => {
					let info = image_info.as_ref().expect("image info populated");
					writes.push(
						vk::WriteDescriptorSet::new()
							.set_dst_set(set)
							.set_dst_binding(0)
							.set_descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
							.set_image_info(std::slice::from_ref(info))
							.map_err(Error::from)?,
					);
				}
			}
		}
		if !writes.is_empty() {
			// SAFETY: fresh unsubmitted sets; retained sources remain live through submission.
			unsafe {
				device.update_descriptor_sets(&writes, &[])?;
			}
		}
		Ok(result)
	}
}
